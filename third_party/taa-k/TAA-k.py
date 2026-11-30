import json
import os
import time
import threading
from typing import Any, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from scipy.stats import genpareto, cramervonmises
from tqdm import tqdm

from reranker import _knee_detection

TEST_DATA_PATH = "test data path"
OUTPUT_JSONL_PATH = "your output path"
PASSAGE_EMBEDDINGS_PATH = "your passage embeddings path"
BASE_URL = "enter your url"
MODEL = "bailian-text-embedding-v4"
DIMENSIONS = 64 
MIN_TOPN = 0 
WINDOW_STEP = 1
MAX_RETRY = 3
SLEEP_S = 0.2
MAX_WORKERS = 4 


def toFloat(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def embedQuery(
    text: str,
    *,
    baseUrl: str,
    token: str,
    model: str,
    dimensions: int | None,
    retry: int = MAX_RETRY,
    sleepS: float = SLEEP_S,
) -> List[float]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {"model": model, "input": [text]}
    if dimensions is not None:
        payload["dimensions"] = dimensions

    lastErr = None
    for i in range(retry + 1):
        try:
            r = requests.post(baseUrl, headers=headers, json=payload, timeout=60)
            r.raise_for_status()
            data = r.json()
            return data["data"][0]["embedding"]
        except Exception as e:
            lastErr = e
            time.sleep(max(sleepS, (2**i) * sleepS))
    raise RuntimeError(f"Query embedding failed: {last_err}")


def buildPassageText(passage: Dict[str, Any]) -> str:
    title = passage.get("title", "") or ""
    text = passage.get("text", "") or ""
    if title:
        return f"{title}\n{text}".strip()
    return text.strip()


def countTokens(text: str) -> int:
    return len((text or "").split())


def collectPassages(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    passages: List[Dict[str, Any]] = []
    for p in item.get("positive_passages", []) or []:
        passages.append(
            {
                "id": p.get("id", ""),
                "text": buildPassageText(p),
                "hasAnswer": bool(p.get("has_answer", False)),
            }
        )
    for p in item.get("negative_passages", []) or []:
        passages.append(
            {
                "id": p.get("id", ""),
                "text": buildPassageText(p),
                "hasAnswer": bool(p.get("has_answer", False)),
            }
        )
    return passages


def computeCosineScores(queryEmb: List[float], docEmbs: List[List[float]]) -> List[float]:
    if not docEmbs:
        return []
    q = np.asarray(queryEmb, dtype=np.float32)
    x = np.asarray(docEmbs, dtype=np.float32)
    q = q / (np.linalg.norm(q) + 1e-12)
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    return (x @ q).tolist()


def computePrf(
    retrievedRelevant: int, retrievedTotal: int, relevantTotal: int
) -> Tuple[float, float, float]:
    precision = (
        float(retrievedRelevant) / float(retrievedTotal)
        if retrievedTotal > 0
        else 0.0
    )
    recall = (
        float(retrievedRelevant) / float(relevantTotal)
        if relevantTotal > 0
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


def evtCvmWindowTruncation(
    scores: List[float], minK: int, maxK: int, step: int
) -> int:
    n = len(scores)
    if n == 0:
        return 0
    minK = max(1, int(minK))
    if n <= minK:
        return n

    maxK = max(minK, int(maxK))
    lastK = min(maxK, n - 5)
    if lastK < minK:
        return min(n, minK)

    step = max(1, int(step))
    scoresArr = np.asarray(scores, dtype=np.float64)
    bestK = min(n, minK)
    minStatistic = float("inf")

    for k in range(minK, lastK + 1, step):
        tailScores = scoresArr[k:]
        if tailScores.size < 5:
            continue
        exceedances = scoresArr[k] - tailScores
        try:
            params = genpareto.fit(exceedances, loc=0)
            cvmRes = cramervonmises(exceedances, "genpareto", args=params)
            if cvmRes.statistic < minStatistic:
                minStatistic = cvmRes.statistic
                bestK = k
        except Exception:
            continue
    return bestK


def processOneQuestion(
    idx: int,
    item: Dict[str, Any],
    *,
    token: str,
    embeddingsById: Dict[str, List[float]],
) -> Dict[str, Any] | None:
    question = (item.get("question", "") or "").strip()
    if not question:
        return None

    passages = collectPassages(item)
    if not passages:
        return None

    passagesWithEmb: List[Dict[str, Any]] = []
    docEmbs: List[List[float]] = []
    for p in passages:
        pid = p.get("id", "")
        emb = embeddingsById.get(pid, None)
        if isinstance(emb, list) and emb:
            passagesWithEmb.append(p)
            docEmbs.append(emb)
    if not passagesWithEmb:
        return None

    searchStart = time.perf_counter()
    print(f"[debug] idx={idx} requesting embedding...")
    queryEmb = embedQuery(
        question,
        baseUrl=BASE_URL,
        token=token,
        model=MODEL,
        dimensions=DIMENSIONS,
    )
    print(f"[debug] idx={idx} embedding received")

    scores = computeCosineScores(queryEmb, docEmbs)
    if len(scores) != len(passagesWithEmb):
        raise RuntimeError("Embedding count does not match passage count")

    for passage, score in zip(passagesWithEmb, scores, strict=True):
        passage["score"] = toFloat(score)

    passagesWithEmb.sort(key=lambda x: x["score"], reverse=True)
    scoreList = [p["score"] for p in passagesWithEmb]
    algoStart = time.perf_counter()
    kneedleTopn = _knee_detection(scoreList, min_topn=MIN_TOPN)
    kneedleTopn = min(kneedleTopn, len(passagesWithEmb))

    nScores = len(scoreList)
    windowRadius = int(np.sqrt(nScores * np.log10(max(nScores, 2))))
    windowMin = max(MIN_TOPN, kneedleTopn - windowRadius)
    windowMax = min(len(passagesWithEmb), kneedleTopn + windowRadius)
    topn = evtCvmWindowTruncation(scoreList, windowMin, windowMax, WINDOW_STEP)
    algoTimeS = time.perf_counter() - algoStart
    topn = min(topn, len(passagesWithEmb))

    selected = passagesWithEmb[:topn]
    retrievedRelevant = sum(1 for p in selected if p["hasAnswer"])
    relevantTotal = sum(1 for p in passagesWithEmb if p["hasAnswer"])
    precision, recall, f1 = computePrf(retrievedRelevant, len(selected), relevantTotal)
    searchTimeS = time.perf_counter() - searchStart

    record = {
        "idx": idx,
        "question": question,
        "topn": topn,
        "kneedle_topn": kneedleTopn,
        "window_min": windowMin,
        "window_max": windowMax,
        "retrieved_relevant": retrievedRelevant,
        "retrieved_total": len(selected),
        "relevant_total": relevantTotal,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "search_time_s": searchTimeS,
        "algo_time_s": algoTimeS,
    }
    return {
        "record": record,
        "retrieved_relevant": retrievedRelevant,
        "retrieved_total": len(selected),
        "relevant_total": relevantTotal,
        "topn": topn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate(path: str, outputPath: str) -> None:
    token = os.getenv("EMBEDDING_API_KEY", "group-test-x8vfgr414racv22d")
    print(
        f"[debug] EMBEDDING_API_KEY set: {bool(os.getenv('EMBEDDING_API_KEY'))}, "
        f"token_prefix: {token[:8] if token else '<empty>'}"
    )
    if not token:
        raise SystemExit("Missing token: please set the EMBEDDING_API_KEY environment variable")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Invalid test data format: expected a top-level list")

    os.makedirs(os.path.dirname(outputPath), exist_ok=True)
    embeddingsById, embDim = loadPassageEmbeddings(PASSAGE_EMBEDDINGS_PATH)
    if DIMENSIONS is not None and embDim != DIMENSIONS:
        raise ValueError(f"Embedding dimension mismatch: file={embDim} config={DIMENSIONS}")

    fileLock = threading.Lock()
    startIdx = 0
    if os.path.exists(outputPath):
        with open(outputPath, "r", encoding="utf-8") as fIn:
            for line in fIn:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                idx = obj.get("idx", None)
                if isinstance(idx, int) and idx >= startIdx:
                    startIdx = idx + 1
    if startIdx == 0:
        with open(outputPath, "w", encoding="utf-8"):
            pass

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [
            ex.submit(
                processOneQuestion, idx, item, token=token, embeddingsById=embeddingsById
            )
            for idx, item in enumerate(data)
            if idx >= startIdx
        ]

        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Evaluating TAA-k",
        ):
            result = fut.result()
            if not result:
                continue

            record = result["record"]
            with fileLock:
                with open(outputPath, "a", encoding="utf-8") as fOut:
                    fOut.write(json.dumps(record, ensure_ascii=False) + "\n")



if __name__ == "__main__":
    evaluate(TEST_DATA_PATH, OUTPUT_JSONL_PATH)
