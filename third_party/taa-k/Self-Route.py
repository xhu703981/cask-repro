import json
import os
import time
import threading
from typing import Any, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
import torch
from transformers import AutoModel, AutoTokenizer

TEST_DATA_PATH = "test data path"
OUTPUT_JSONL_PATH = "your output path"
PASSAGE_EMBEDDINGS_PATH = "your passage embeddings path"
BASE_URL = "enter your url"
MODEL = "bailian-text-embedding-v4"
DIMENSIONS = 64
MIN_TOPN = 0 
TOPK_SEED = 15 
MAX_RETRY = 3
SLEEP_S = 0.2
MAX_WORKERS = 4

USE_CONTRIEVER = False
CONTRIEVER_MODEL_NAME = "facebook/contriever"
CONTRIEVER_BATCH_SIZE = 32
CONTRIEVER_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LLM_ENDPOINT = "enter your url"
LLM_API_KEY = "enter your api key"
LLM_MODEL = "gpt-4o"
IN_CONTEXT_EXAMPLES = ""
LLM_MAX_TOKENS = 256

_contriever_lock = threading.Lock()
_contriever_tokenizer = None
_contriever_model = None


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def embed_query(
    text: str,
    *,
    base_url: str,
    token: str,
    model: str,
    dimensions: int | None,
    retry: int = MAX_RETRY,
    sleep_s: float = SLEEP_S,
) -> List[float]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {"model": model, "input": [text]}
    if dimensions is not None:
        payload["dimensions"] = dimensions

    last_err = None
    for i in range(retry + 1):
        try:
            r = requests.post(base_url, headers=headers, json=payload, timeout=60)
            r.raise_for_status()
            data = r.json()
            return data["data"][0]["embedding"]
        except Exception as e: 
            last_err = e
            time.sleep(max(sleep_s, (2**i) * sleep_s))
    raise RuntimeError(f"Query embedding failed: {last_err}")


def _get_contriever():
    global _contriever_model, _contriever_tokenizer
    if _contriever_model is not None and _contriever_tokenizer is not None:
        return _contriever_tokenizer, _contriever_model
    with _contriever_lock:
        if _contriever_model is None or _contriever_tokenizer is None:
            _contriever_tokenizer = AutoTokenizer.from_pretrained(CONTRIEVER_MODEL_NAME)
            _contriever_model = AutoModel.from_pretrained(CONTRIEVER_MODEL_NAME)
            _contriever_model.to(CONTRIEVER_DEVICE)
            _contriever_model.eval()
    return _contriever_tokenizer, _contriever_model


def _mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def embed_texts_contriever(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    tokenizer, model = _get_contriever()
    out: List[List[float]] = []
    with torch.no_grad():
        for i in range(0, len(texts), CONTRIEVER_BATCH_SIZE):
            batch = texts[i : i + CONTRIEVER_BATCH_SIZE]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(CONTRIEVER_DEVICE)
            model_out = model(**encoded)
            pooled = _mean_pooling(model_out.last_hidden_state, encoded["attention_mask"])
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            out.extend(pooled.cpu().tolist())
    return out


def _build_passage_text(passage: Dict[str, Any]) -> str:
    title = passage.get("title", "") or ""
    text = passage.get("text", "") or ""
    if title:
        return f"{title}\n{text}".strip()
    return text.strip()


def _count_tokens(text: str) -> int:
    return len((text or "").split())


def _collect_passages(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    passages: List[Dict[str, Any]] = []
    for p in item.get("positive_passages", []) or []:
        passages.append(
            {
                "id": p.get("id", ""),
                "text": _build_passage_text(p),
                "has_answer": bool(p.get("has_answer", False)),
            }
        )
    for p in item.get("negative_passages", []) or []:
        passages.append(
            {
                "id": p.get("id", ""),
                "text": _build_passage_text(p),
                "has_answer": bool(p.get("has_answer", False)),
            }
        )
    return passages


def _compute_cosine_scores(query_emb: List[float], doc_embs: List[List[float]]) -> List[float]:
    if not doc_embs:
        return []
    q = np.asarray(query_emb, dtype=np.float32)
    X = np.asarray(doc_embs, dtype=np.float32)
    q = q / (np.linalg.norm(q) + 1e-12)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return (X @ q).tolist()


def _compute_prf(
    retrieved_relevant: int, retrieved_total: int, relevant_total: int
) -> Tuple[float, float, float]:
    precision = (
        float(retrieved_relevant) / float(retrieved_total)
        if retrieved_total > 0
        else 0.0
    )
    recall = (
        float(retrieved_relevant) / float(relevant_total)
        if relevant_total > 0
        else 0.0
    )
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def loadPassageEmbeddings(path: str) -> Tuple[Dict[str, List[float]], int]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Embedding file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError("Invalid embedding file format: expected a top-level list")
    embeddingsById: Dict[str, List[float]] = {}
    embDim = 0
    for row in rows:
        pid = row.get("id", "")
        emb = row.get("embedding", None)
        if not (isinstance(pid, str) and pid and isinstance(emb, list) and emb):
            continue
        if embDim == 0:
            embDim = len(emb)
        if len(emb) != embDim:
            raise ValueError("Embedding dimension mismatch. Please check the file content.")
        embeddingsById[pid] = emb
    if embDim == 0:
        raise ValueError("Embedding file is empty or missing the embedding field")
    return embeddingsById, embDim


def _extract_json(text: str) -> Dict[str, Any] | None:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None


def _llm_should_continue(question: str, context: str) -> Tuple[bool, Dict[str, Any]]:
    prompt = (
        "Answer the question based on the given passages. Only give me the answer and do not output any other words. "
        "If the question cannot be answered based on the information in the article, write \"unanswerable\". "
        f"{IN_CONTEXT_EXAMPLES} "
        "The following are given passages. "
        f"Text: {context}\n"
        "Answer the question based on the given passages. Only give me the answer and do not output any other words. "
        "If the question cannot be answered based on the information in the article, write \"unanswerable\". "
        f"Question: {question}\n"
        "Answer:"
    )

    if not LLM_API_KEY:
        raise SystemExit("Missing LLM_API_KEY configuration")
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": LLM_MAX_TOKENS,
    }
    r = requests.post(LLM_ENDPOINT, headers=headers, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    content = data["choices"][0]["message"]["content"] or ""
    normalized = content.strip().lower()
    if "unanswerable" in normalized:
        return True, {"raw": content, "parsed": None}
    return False, {"raw": content, "parsed": None}


def processonequestion(
    idx: int,
    item: Dict[str, Any],
    *,
    token: str,
    embeddingsById: Dict[str, List[float]],
) -> Dict[str, Any] | None:
    question = (item.get("question", "") or "").strip()
    if not question:
        return None

    passages = _collect_passages(item)
    if not passages:
        return None

    if USE_CONTRIEVER:
        passagesWithEmb = passages
        doc_texts = [p["text"] for p in passagesWithEmb]
        doc_embs = embed_texts_contriever(doc_texts)
        if not doc_embs:
            return None
        query_emb = embed_texts_contriever([question])[0]
    else:
        passagesWithEmb: List[Dict[str, Any]] = []
        doc_embs: List[List[float]] = []
        for p in passages:
            pid = p.get("id", "")
            emb = embeddingsById.get(pid, None) if embeddingsById else None
            if isinstance(emb, list) and emb:
                passagesWithEmb.append(p)
                doc_embs.append(emb)
        if not passagesWithEmb:
            return None

        query_emb = embed_query(
            question,
            base_url=BASE_URL,
            token=token,
            model=MODEL,
            dimensions=DIMENSIONS,
        )

    scores = _compute_cosine_scores(query_emb, doc_embs)
    if len(scores) != len(passagesWithEmb):
        raise RuntimeError("Embedding count does not match passage count")

    for passage, score in zip(passagesWithEmb, scores, strict=True):
        passage["score"] = _to_float(score)

    passagesWithEmb.sort(key=lambda x: x["score"], reverse=True)
    algo_start = time.perf_counter()
    top_seed = passagesWithEmb[: min(TOPK_SEED, len(passagesWithEmb))]
    seed_context = "\n\n".join(
        f"[{i + 1}] {p['text']}" for i, p in enumerate(top_seed)
    )

    should_continue, llm_payload = _llm_should_continue(question, seed_context)
    if should_continue:
        selected = passagesWithEmb
    else:
        selected = top_seed

    algo_time_s = time.perf_counter() - algo_start
    topn = max(MIN_TOPN, len(selected))
    selected = selected[:topn]
    

    retrieved_relevant = sum(1 for p in selected if p["has_answer"])
    relevant_total = sum(1 for p in passagesWithEmb if p["has_answer"])

    precision, recall, f1 = _compute_prf(
        retrieved_relevant, len(selected), relevant_total
    )

    record = {
        "idx": idx,
        "question": question,
        "topn": len(selected),
        "retrieved_relevant": retrieved_relevant,
        "retrieved_total": len(selected),
        "relevant_total": relevant_total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "self_route_continue": bool(should_continue),
        "self_route_seed_k": len(top_seed),
        "self_route_llm": llm_payload,
        "algo_time_s": algo_time_s,
    }
    return {
        "record": record,
        "retrieved_relevant": retrieved_relevant,
        "retrieved_total": len(selected),
        "relevant_total": relevant_total,
        "topn": len(selected),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate(path: str, output_path: str) -> None:
    token = os.getenv("EMBEDDING_API_KEY", "group-test-x8vfgr414racv22d")
    if not token:
        raise SystemExit("Missing token: please set the EMBEDDING_API_KEY environment variable")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Invalid test data format: expected a top-level list")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    embeddingsById = None
    if not USE_CONTRIEVER:
        embeddingsById, embDim = loadPassageEmbeddings(PASSAGE_EMBEDDINGS_PATH)
        if DIMENSIONS is not None and embDim != DIMENSIONS:
            raise ValueError(f"Embedding dimension mismatch: file={embDim} config={DIMENSIONS}")

    file_lock = threading.Lock()
    start_idx = 0
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f_in:
            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                idx = obj.get("idx", None)
                if isinstance(idx, int) and idx >= start_idx:
                    start_idx = idx + 1
    if start_idx == 0:
        with open(output_path, "w", encoding="utf-8"):
            pass

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [
            ex.submit(processonequestion, idx, item, token=token, embeddingsById=embeddingsById)
            for idx, item in enumerate(data)
            if idx >= start_idx
        ]

        for fut in as_completed(futures):
            result = fut.result()
            if not result:
                continue

            record = result["record"]
            with file_lock:
                with open(output_path, "a", encoding="utf-8") as f_out:
                    f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

    if not futures:
        raise RuntimeError("No questions to evaluate. Please check the dataset content.")


if __name__ == "__main__":
    evaluate(TEST_DATA_PATH, OUTPUT_JSONL_PATH)
