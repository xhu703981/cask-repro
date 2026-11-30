"""Chain corpus, embed, retrieve, CASK, generation, and evaluation.

`python -m cask pipeline --dry-run` prints every stage, model id, and path.
It does not write files and does not open a socket. A run resumes when the
stage's jsonl already has that query. Nothing here imports archive/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cask.baselines import (
    ab_rag_k,
    adaptive_k,
    describe as describe_baselines,
    dynamicrag_k,
    dynamicrag_prompt,
    llm_k,
    load_baselines,
    self_route_k,
    surprise_k,
    taa_k,
)
from cask.config import load_experiment, load_method_config, load_yaml
from cask.corpus import describe as describe_corpus
from cask.corpus import load_corpus_config, load_queries, load_units
from cask.embed import describe as describe_embed
from cask.embed import load_embed_config, matrix_path, write_missing
from cask.evaluate import (
    clip_answer,
    context_tokens,
    copy_shipped,
    describe as describe_eval,
    load_eval_config,
    mixture_rows,
    parse_judge,
    quality_rows,
    resolve_pair,
    retrieval_score,
    token_rows,
    write_tables,
)
from cask.generate import build_context, describe as describe_generate, render_prompt
from cask.llm import StubClient, openrouter_complete
from cask.method import estimate_k, executed_k, temperature_from_b
from cask.method import all_pairs_mean_cosine
from cask.paths import repo_root
from cask.retrieve import (
    bm25_scores,
    dense_scores,
    describe as describe_retrieve,
    hybrid_order,
    load_cache,
    rerank_pool,
    save_cache,
    top_indices,
)


def load_pipeline(path: Path) -> dict:
    cfg = load_yaml(path)
    for key in (
        "stages",
        "run_dir",
        "corpora",
        "embeddings",
        "baselines",
        "generation",
        "evaluation",
        "estimate",
        "k_scores",
        "context_order",
        "embed_under_run_dir",
        "rerank_cache_under_run_dir",
        "analysis_under_run_dir",
        "labels",
        "labels_format",
    ):
        if key not in cfg:
            raise ValueError(f"{path} is missing {key}")
    if cfg["k_scores"] != "dense_full_corpus":
        raise ValueError("k_scores must be dense_full_corpus. That is the score vector the runners used.")
    if cfg["context_order"] not in {"reranked_pool", "hybrid_rrf"}:
        raise ValueError("context_order must be reranked_pool or hybrid_rrf")
    return cfg


def _root_path(cfg: dict, key: str, root: Path) -> Path:
    return root / cfg[key]


def _retrieve_block(cfg: dict) -> dict:
    if "retrieve" not in cfg:
        raise ValueError("pipeline config is missing retrieve")
    block = cfg["retrieve"]
    for key in (
        "dense_candidate_pool",
        "reranker",
        "reranker_max_length",
        "reranker_batch",
        "reranker_backend",
        "rerank_cache",
        "hybrid",
    ):
        if key not in block:
            raise ValueError(f"retrieve is missing {key}")
    return block


def describe_pipeline(path: Path, run_dir: Path | None = None) -> str:
    root = repo_root()
    cfg = load_pipeline(path)
    corpora = load_corpus_config(_root_path(cfg, "corpora", root))
    embed = load_embed_config(_root_path(cfg, "embeddings", root))
    embed["_dry_run"] = True
    retrieve = _retrieve_block(cfg)
    baselines = load_baselines(_root_path(cfg, "baselines", root))
    generation = load_yaml(_root_path(cfg, "generation", root))
    for key in ("context_separator", "context_char_limit"):
        if key not in generation:
            raise ValueError(f"generation config is missing {key}")
    evaluation = load_eval_config(_root_path(cfg, "evaluation", root))
    estimate = load_experiment(_root_path(cfg, "estimate", root))
    method = load_method_config(_root_path(cfg, "method", root)) if "method" in cfg else load_method_config()
    lines = [
        "pipeline",
        f"config: {path}",
        f"run_dir: {run_dir or cfg['run_dir']}",
        f"stages: {', '.join(cfg['stages'])}",
        f"k_scores: {cfg['k_scores']}",
        f"context_order: {cfg['context_order']}",
        f"estimate: {estimate['id']} formula={estimate['formula']}",
        f"method: {method['formula']} b={method['b_definition']}",
        describe_corpus(corpora, root),
        describe_embed(embed, root, corpora["corpora"], corpora["qtypes"]),
        describe_retrieve(retrieve, root),
        describe_baselines(baselines),
        describe_generate(generation, root),
        describe_eval(evaluation, root),
        "files_written: none",
        "network_calls: no",
    ]
    return "\n".join(lines)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _complete(purpose: str, generation: dict, messages: list[dict], replies: dict | None, client: StubClient | None):
    max_tokens = generation["max_tokens"]
    if replies is not None:
        if purpose not in replies:
            raise KeyError(f"smoke replies is missing {purpose}")
        if client is not None:
            client.complete(
                model=generation["model"],
                temperature=float(generation["temperature"]),
                messages=messages,
                max_tokens=max_tokens,
            )
        return replies[purpose]
    return openrouter_complete(
        model=generation["model"],
        temperature=float(generation["temperature"]),
        messages=messages,
        max_tokens=max_tokens,
    )


def _load_labels(path: Path, fmt: str) -> dict:
    if fmt == "json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {key: {int(chunk): int(label) for chunk, label in value.items()} for key, value in raw.items()}
    labels: dict[str, dict[int, int]] = {}
    for row in _read_jsonl(path):
        key = f"{row['corpus']}|{row.get('qtype', row.get('question_type'))}|{row.get('query_id', row.get('question_id'))}"
        labels.setdefault(key, {})[int(row["chunk_id"])] = int(row["label"])
    return labels


def run_stage(name: str, path: Path, *, dry_run: bool, run_dir: Path | None) -> int:
    if name != "pipeline" and not dry_run:
        print(f"{name}: running inside the pipeline chain")
    if name == "pipeline" or not dry_run:
        return run_pipeline(path, dry_run=dry_run, run_dir=run_dir, replies=None)
    text = describe_pipeline(path, run_dir)
    if name == "pipeline":
        print(text)
        return 0
    blocks = []
    current = []
    for line in text.splitlines():
        if line.startswith("stage: ") and current:
            blocks.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append(current)
    wanted = {"baselines": "retrieve", "corpus": "corpus", "embed": "embed", "retrieve": "retrieve", "generate": "generate", "evaluate": "evaluate"}
    label = wanted[name]
    printed = [block for block in blocks if block and block[0] == f"stage: {label}"]
    if name == "retrieve":
        printed = [block for block in blocks if block and block[0] in {"stage: retrieve", "stage: baselines"}]
    if not printed:
        print(text)
    else:
        for block in printed:
            print("\n".join(block))
    print("files_written: none")
    print("network_calls: no")
    return 0


def run_pipeline(path: Path, *, dry_run: bool, run_dir: Path | None, replies: dict | None) -> int:
    if dry_run:
        print(describe_pipeline(path, run_dir))
        return 0
    root = repo_root()
    cfg = load_pipeline(path)
    destination = run_dir or (root / cfg["run_dir"] if cfg["run_dir"] else None)
    if replies is None and "replies" in cfg:
        replies = cfg["replies"]
    if destination is None:
        raise ValueError("pass --run-dir or set run_dir in the pipeline config")
    if not destination.is_absolute():
        destination = root / destination
    corpora_cfg = load_corpus_config(root / cfg["corpora"])
    embed_cfg = load_embed_config(root / cfg["embeddings"])
    retrieve_cfg = _retrieve_block(cfg)
    base = destination if cfg["embed_under_run_dir"] else root
    baselines = load_baselines(root / cfg["baselines"])
    generation = load_yaml(root / cfg["generation"])
    evaluation = load_eval_config(root / cfg["evaluation"])
    prompt = (root / generation["prompt_file"]).read_text(encoding="utf-8")
    route_prompt = (root / baselines["self_route"]["prompt_file"]).read_text(encoding="utf-8")
    llm_prompt = (root / baselines["llm_k"]["prompt_file"]).read_text(encoding="utf-8")
    judge_prompt = (root / evaluation["judge_prompt_file"]).read_text(encoding="utf-8")
    client = StubClient() if replies is not None else None
    missing = []
    loaded = []
    for corpus in corpora_cfg["corpora"]:
        unit_path = root / corpus["units"]
        if not unit_path.is_file():
            missing.append(str(corpus["units"]))
            continue
        units = load_units(unit_path, corpora_cfg["units"]["format"], corpora_cfg["units"]["columns"])
        queries = {}
        qtexts = {}
        for qtype in corpora_cfg["qtypes"]:
            rel = corpora_cfg["queries"]["pattern"].format(
                root=corpora_cfg["queries"]["root"], corpus=corpus["id"], qtype=qtype
            )
            qpath = root / rel
            if not qpath.is_file():
                missing.append(rel)
                continue
            rows = load_queries(qpath, corpora_cfg["queries"]["id_field"], corpora_cfg["queries"]["text_field"])
            queries[qtype] = rows
            qtexts[qtype] = [row["text"] for row in rows]
        loaded.append((corpus, units, queries, qtexts))
    if missing:
        print("MISSING")
        for item in missing:
            print(f"  MISSING  {item}")
        print("files_written: none")
        print("network_calls: no")
        return 2
    label_path = root / cfg["labels"]
    if not label_path.is_file():
        print(f"MISSING  {cfg['labels']}")
        print("files_written: none")
        return 2
    labels = _load_labels(label_path, cfg["labels_format"])
    written_matrices = []
    for corpus, units, queries, qtexts in loaded:
        written_matrices.extend(
            write_missing(
                embed_cfg,
                base,
                embed_cfg["primary"],
                corpus["id"],
                [unit["text"] for unit in units],
                qtexts,
            )
        )
    cache_path = (destination if cfg["rerank_cache_under_run_dir"] else root) / retrieve_cfg["rerank_cache"]
    cache = load_cache(cache_path)
    budgets = []
    done = {
        (row["corpus"], row["qtype"], row["question_id"])
        for row in _read_jsonl(destination / "budgets.jsonl")
    }
    judgments = []
    retrieval_rows = []
    pool = int(retrieve_cfg["dense_candidate_pool"])
    for corpus, units, queries, _qtexts in loaded:
        doc_path = matrix_path(base / embed_cfg["models"][embed_cfg["primary"]]["output_dir"], corpus["id"], None)
        documents = np.load(doc_path)
        from cask.method import l2_normalize

        documents = l2_normalize(documents)
        temperature = temperature_from_b(all_pairs_mean_cosine(documents))
        texts = [unit["text"] for unit in units]
        for qtype, rows in queries.items():
            qpath = matrix_path(
                base / embed_cfg["models"][embed_cfg["primary"]]["output_dir"], corpus["id"], qtype
            )
            qmat = l2_normalize(np.load(qpath))
            for row, vector in zip(rows, qmat):
                if (corpus["id"], qtype, row["id"]) in done:
                    continue
                scores = dense_scores(documents, vector)
                order = np.argsort(-scores, kind="mergesort")
                sorted_scores = scores[order]
                k_hat = estimate_k(scores, temperature)
                k_eval = executed_k(k_hat, pool)
                pool_ids = [int(i) for i in top_indices(scores, pool)]
                reranked = rerank_pool(
                    retrieve_cfg,
                    cache,
                    corpus=corpus["id"],
                    qtype=qtype,
                    question_id=row["id"],
                    query=row["text"],
                    pool_ids=pool_ids,
                    texts=texts,
                )
                lexical = bm25_scores(texts, row["text"], retrieve_cfg["hybrid"]["token_pattern"])
                hybrid = [
                    int(i)
                    for i in hybrid_order(
                        scores,
                        lexical,
                        dense_weight=float(retrieve_cfg["hybrid"]["dense_weight"]),
                        bm25_weight=float(retrieve_cfg["hybrid"]["bm25_weight"]),
                        rrf_constant=int(retrieve_cfg["hybrid"]["rrf_constant"]),
                        pool=pool,
                    )
                ]
                context_order = reranked if cfg["context_order"] == "reranked_pool" else hybrid
                scope = "global" if "global" in qtype else "local"
                methods = {"cask": k_eval}
                methods["adaptive_k"] = adaptive_k(sorted_scores, baselines["adaptive_k"])
                methods["taa_k"] = taa_k(sorted_scores, baselines["taa_k"])
                methods["surprise"] = surprise_k(sorted_scores, baselines["surprise"])
                for fixed in baselines["fixed_k"]:
                    methods[f"fixed_{fixed}"] = int(fixed)
                route_ids = context_order[: int(baselines["self_route"]["seed_k"])]
                route_context = build_context(
                    [texts[i] for i in route_ids],
                    "\n\n",
                    baselines["self_route"]["route_max_context_chars"],
                )
                route_reply = _complete(
                    "self_route",
                    {
                        "model": generation["model"],
                        "temperature": generation["temperature"],
                        "max_tokens": baselines["self_route"]["route_max_tokens"],
                    },
                    [{"role": "user", "content": route_prompt.format(context=route_context, question=row["text"])}],
                    replies,
                    client,
                )
                methods["self_route"] = self_route_k(route_reply, baselines["self_route"])
                llm_reply = _complete(
                    "llm_k",
                    baselines["llm_k"],
                    [
                        {
                            "role": "user",
                            "content": llm_prompt.format(
                                desc=corpus["description"], question=row["text"]
                            ),
                        }
                    ],
                    replies,
                    client,
                )
                methods["llm_k"] = llm_k(llm_reply, int(baselines["evaluation_pool"]))
                docs = [{"title": unit["document_id"], "text": unit["text"]} for unit in units[: int(baselines["dynamicrag"]["candidate_pool"])]]
                dynamicrag_prompt(row["text"], docs)
                dyn_model = baselines["dynamicrag"]["selected_model"]
                if not dyn_model:
                    raise ValueError(
                        "dynamicrag.selected_model is null. Name gasolsun/DynamicRAG-7B or "
                        "gasolsun/DynamicRAG-8B in the config. The pipeline does not choose."
                    )
                dyn_reply = _complete(
                    "dynamicrag",
                    {
                        "model": dyn_model,
                        "temperature": generation["temperature"],
                        "max_tokens": generation["max_tokens"],
                    },
                    [{"role": "user", "content": "dynamicrag"}],
                    replies,
                    client,
                )
                methods["dynamicrag"] = dynamicrag_k(dyn_reply, baselines["dynamicrag"], len(docs))
                if "smoke_selected_k" in baselines["ab_rag"]:
                    methods["ab_rag"] = ab_rag_k(baselines["ab_rag"], int(baselines["ab_rag"]["smoke_selected_k"]))
                elif replies is None:
                    methods["ab_rag"] = ab_rag_k(baselines["ab_rag"], None)
                else:
                    methods["ab_rag"] = None
                budgets.append(
                    {
                        "corpus": corpus["id"],
                        "qtype": qtype,
                        "question_id": row["id"],
                        "scope": scope,
                        "temperature": temperature,
                        "K_hat": k_hat,
                        "K_eval": k_eval,
                        **{f"K_{name}": value for name, value in methods.items()},
                    }
                )
                _append_jsonl(destination / "budgets.jsonl", budgets[-1])
                cask_ids = context_order[:k_eval]
                cask_answer = _complete(
                    "generate",
                    generation,
                    [{"role": "user", "content": render_prompt(prompt, row["text"], [texts[i] for i in cask_ids], generation["context_separator"], generation["context_char_limit"])}],
                    replies,
                    client,
                )
                label_key = f"{corpus['id']}|{qtype}|{row['id']}"
                retrieval_rows.append(
                    {
                        "corpus": corpus["id"],
                        "qtype": qtype,
                        "question_id": row["id"],
                        "method": "cask",
                        **retrieval_score(context_order, labels[label_key], k_eval, int(evaluation["relevant_label_min"])),
                        "context_tokens": context_tokens(units, cask_ids),
                    }
                )
                for name, k_value in methods.items():
                    if name == "cask" or k_value is None:
                        continue
                    ids = context_order[: int(k_value)]
                    answer = _complete(
                        "generate",
                        generation,
                        [{"role": "user", "content": render_prompt(prompt, row["text"], [texts[i] for i in ids], generation["context_separator"], generation["context_char_limit"])}],
                        replies,
                        client,
                    )
                    forward = parse_judge(
                        _complete(
                            "judge",
                            {
                                "model": evaluation["judge_model"],
                                "temperature": evaluation["judge_temperature"],
                                "max_tokens": evaluation["judge_max_tokens"],
                            },
                            [{"role": "user", "content": judge_prompt.format(
                                question=row["text"],
                                answer_a=clip_answer(cask_answer, evaluation["judge_answer_char_limit"]),
                                answer_b=clip_answer(answer, evaluation["judge_answer_char_limit"]),
                            )}],
                            replies,
                            client,
                        ),
                        evaluation["criteria"],
                    )
                    reverse = parse_judge(
                        _complete(
                            "judge_reverse",
                            {
                                "model": evaluation["judge_model"],
                                "temperature": evaluation["judge_temperature"],
                                "max_tokens": evaluation["judge_max_tokens"],
                            },
                            [{"role": "user", "content": judge_prompt.format(
                                question=row["text"],
                                answer_a=clip_answer(answer, evaluation["judge_answer_char_limit"]),
                                answer_b=clip_answer(cask_answer, evaluation["judge_answer_char_limit"]),
                            )}],
                            replies,
                            client,
                        ),
                        evaluation["criteria"],
                    )
                    if forward is None or reverse is None:
                        raise ValueError(f"judge reply did not parse for {name}")
                    resolved = resolve_pair(forward, reverse, evaluation["criteria"])
                    score = float(evaluation["win_score"][resolved["overall"]])
                    judgments.append(
                        {
                            "corpus": corpus["id"],
                            "qtype": qtype,
                            "question_id": row["id"],
                            "scope": scope,
                            "baseline": name,
                            "overall": resolved["overall"],
                            "score": score,
                            "tokens_method": context_tokens(units, cask_ids),
                            "tokens_baseline": context_tokens(units, ids),
                        }
                    )
                    retrieval_rows.append(
                        {
                            "corpus": corpus["id"],
                            "qtype": qtype,
                            "question_id": row["id"],
                            "method": name,
                            **retrieval_score(context_order, labels[label_key], int(k_value), int(evaluation["relevant_label_min"])),
                            "context_tokens": context_tokens(units, ids),
                        }
                    )
    save_cache(cache_path, cache)
    if not budgets and done:
        print(f"resume: every query is already in {destination / 'budgets.jsonl'}")
        print("network_calls: no" if replies is not None else "network_calls: only if a client is configured")
        return 0
    destination.mkdir(parents=True, exist_ok=True)
    budget_frame = pd.DataFrame(_read_jsonl(destination / "budgets.jsonl"))
    budget_path = destination / "budgets.csv"
    budget_frame.to_csv(budget_path, index=False)
    judgment_frame = pd.DataFrame(judgments)
    judgment_frame.to_csv(destination / "judgments.csv", index=False)
    retrieval_frame = pd.DataFrame(retrieval_rows)
    retrieval_frame.to_csv(destination / "retrieval.csv", index=False)
    rng = np.random.default_rng(int(evaluation["seed"]))
    tables = {
        "answer_quality_significance.csv": quality_rows(judgment_frame, int(evaluation["bootstrap_draws"]), rng),
        "token_significance.csv": token_rows(judgment_frame, int(evaluation["bootstrap_draws"]), rng),
        "mixture_sensitivity.csv": mixture_rows(
            judgment_frame, [float(pi) for pi in evaluation["mixture_pi_local"]], int(evaluation["bootstrap_draws"]), rng
        ),
        "retrieval_summary.csv": retrieval_frame.groupby("method", as_index=False)[["f1", "context_tokens"]].mean(),
    }
    analysis = destination / "paper_analysis" if cfg["analysis_under_run_dir"] else root / evaluation["analysis_dir"]
    write_tables(tables, analysis)
    notes = copy_shipped(evaluation, analysis, root)
    print(f"queries: {len(budgets)}")
    print(f"matrices_written: {len(written_matrices)}")
    print(f"analysis: {analysis}")
    for note in notes:
        print(note)
    print("network_calls: no" if replies is not None else "network_calls: openrouter")
    return 0
