import json
import math
import os
import time
import threading
from typing import Any, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from scipy.stats import genpareto, cramervonmises

TEST_DATA_PATH = "test data path"
OUTPUT_JSONL_PATH = "your output path"
PASSAGE_EMBEDDINGS_PATH = "your passage embeddings path"
BASE_URL = "enter your url"
MODEL = "bailian-text-embedding-v4"
DIMENSIONS = 64 
MIN_TOPN = 0
P_VALUE_THRESHOLD = 0.1  # p-value
LEFT_TRIM_RATIO = 0.05 
RIGHT_TRIM_RATIO = 0.05
MIN_NOISE_RATIO = 0.30 
MIN_EXCESS_COUNT = 5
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



class TrueSurpriseTruncation:
    def __init__(
        self,
        scores: List[float],
        *,
        leftTrimRatio: float = LEFT_TRIM_RATIO,
        rightTrimRatio: float = RIGHT_TRIM_RATIO,
        minNoiseRatio: float = MIN_NOISE_RATIO,
        minExcessCount: int = MIN_EXCESS_COUNT,
    ):
        self.rawScores = np.asarray(scores, dtype=np.float64)
        self.leftTrimRatio = max(0.0, min(0.49, float(leftTrimRatio)))
        self.rightTrimRatio = max(0.0, min(0.49, float(rightTrimRatio)))
        self.minNoiseRatio = max(0.05, min(0.95, float(minNoiseRatio)))
        self.minExcessCount = max(3, int(minExcessCount))
        self.bestThreshold = None
        self.bestParams = None
        self.bestCvm = float("inf")

    def _fit_gpd_and_compute_cvm(self, data: np.ndarray, threshold: float) -> Tuple[float, Tuple[float, float, float] | None]:
        excess = data[data > threshold] - threshold
        if excess.size < self.minExcessCount:
            return float("inf"), None
        try:
            params = genpareto.fit(excess, floc=0)
            res = cramervonmises(excess, "genpareto", args=params)
            return float(res.statistic), params
        except Exception:
            return float("inf"), None

    def _find_middle_interval(self, sortedScores: np.ndarray) -> np.ndarray:
        n = sortedScores.size
        if n <= 2:
            return sortedScores
        left = int(n * self.leftTrimRatio)
        right = int(n * (1.0 - self.rightTrimRatio))
        left = max(0, min(left, n - 1))
        right = max(left + 1, min(right, n))
        middle = sortedScores[left:right]
        return middle if middle.size > 0 else sortedScores

    def _fit_best_noise_distribution(self) -> None:
        sortedScores = np.sort(self.rawScores)
        middle = self._find_middle_interval(sortedScores)
        m = middle.size
        if m == 0:
            return

        minNoiseLen = max(self.minExcessCount + 1, int(m * self.minNoiseRatio))
        minNoiseLen = min(minNoiseLen, m)

        bestJ = m
        bestCvm = float("inf")
        bestParams = None
        bestThreshold = float(middle[0])

        for j in range(m, minNoiseLen - 1, -1):
            noiseData = middle[:j]
            if noiseData.size <= self.minExcessCount:
                continue
            threshold = float(noiseData[0])
            cvmStat, params = self._fit_gpd_and_compute_cvm(noiseData, threshold)
            if cvmStat < bestCvm:
                bestCvm = cvmStat
                bestJ = j
                bestParams = params
                bestThreshold = threshold

        if bestParams is None:
            self.bestThreshold = float(middle[0])
            self.bestParams = (0.0, 0.0, 1.0)
            self.bestCvm = float("inf")
            return

        _ = bestJ  
        self.bestThreshold = bestThreshold
        self.bestParams = bestParams
        self.bestCvm = bestCvm

    def calculate_surprise_scores(self) -> np.ndarray:
        if self.rawScores.size == 0:
            return np.asarray([], dtype=np.float64)
        self._fit_best_noise_distribution()

        threshold = float(self.bestThreshold if self.bestThreshold is not None else np.min(self.rawScores))
        params = self.bestParams if self.bestParams is not None else (0.0, 0.0, 1.0)
        c, loc, scale = params
        scale = max(float(scale), 1e-12)

        sScores: List[float] = []
        for x in self.rawScores:
            xVal = float(x)
            if xVal <= threshold:
                sScores.append(0.0)
                continue
            exc = xVal - threshold
            try:
                cdfVal = float(genpareto.cdf(exc, c, loc, scale))
            except Exception:
                cdfVal = 1.0
            pValue = max(1.0 - cdfVal, 1e-10)
            sScores.append(-math.log(pValue))
        return np.asarray(sScores, dtype=np.float64)

    def truncate(
        self,
        *,
        pValueThreshold: float = P_VALUE_THRESHOLD,
        minTopn: int = MIN_TOPN,
    ) -> Tuple[int, np.ndarray, np.ndarray]:
        sScores = self.calculate_surprise_scores()
        if sScores.size == 0:
            return 0, np.asarray([], dtype=bool), sScores

        pValueThreshold = max(1e-10, min(float(pValueThreshold), 0.999999))
        sThreshold = -math.log(pValueThreshold)
        keepMask = sScores > sThreshold

        k = 0
        for keep in keepMask.tolist():
            if keep:
                k += 1
            else:
                break
        if minTopn > 0:
            k = max(k, minTopn)
        k = min(k, sScores.size)

        return k, keepMask, sScores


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

    queryEmb = embedQuery(
        question,
        baseUrl=BASE_URL,
        token=token,
        model=MODEL,
        dimensions=DIMENSIONS,
    )

    scores = computeCosineScores(queryEmb, docEmbs)
    if len(scores) != len(passagesWithEmb):
        raise RuntimeError("Embedding count does not match passage count")

    for passage, score in zip(passagesWithEmb, scores, strict=True):
        passage["score"] = toFloat(score)

    passagesWithEmb.sort(key=lambda x: x["score"], reverse=True)
    scoreList = [p["score"] for p in passagesWithEmb]

    algoStart = time.perf_counter()
    truncator = TrueSurpriseTruncation(
        scoreList,
        leftTrimRatio=LEFT_TRIM_RATIO,
        rightTrimRatio=RIGHT_TRIM_RATIO,
        minNoiseRatio=MIN_NOISE_RATIO,
        minExcessCount=MIN_EXCESS_COUNT,
    )
    topn, keepMask, sScores = truncator.truncate(
        pValueThreshold=P_VALUE_THRESHOLD,
        minTopn=MIN_TOPN,
    )
    algoTimeS = time.perf_counter() - algoStart
    topn = min(topn, len(passagesWithEmb))

    selected = passagesWithEmb[:topn]

    retrievedRelevant = sum(1 for p in selected if p["hasAnswer"])
    relevantTotal = sum(1 for p in passagesWithEmb if p["hasAnswer"])
    precision, recall, f1 = computePrf(retrievedRelevant, len(selected), relevantTotal)

    record = {
        "idx": idx,
        "question": question,
        "topn": topn,
        "retrieved_relevant": retrievedRelevant,
        "retrieved_total": len(selected),
        "relevant_total": relevantTotal,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "surprise_threshold": -math.log(max(P_VALUE_THRESHOLD, 1e-10)),
        "best_noise_threshold": truncator.bestThreshold,
        "best_noise_cvm": truncator.bestCvm,
        "keep_count_by_mask": int(np.sum(keepMask)) if keepMask.size else 0,
        "max_surprise": float(np.max(sScores)) if sScores.size else 0.0,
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
    if not token:
        raise SystemExit("Missing token: please set the EMBEDDING_API_KEY environment variable")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Invalid test data format: expected a top-level list")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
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

        for fut in as_completed(futures):
            result = fut.result()
            if not result:
                continue

            record = result["record"]
            with fileLock:
                with open(outputPath, "a", encoding="utf-8") as fOut:
                    fOut.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    evaluate(TEST_DATA_PATH, OUTPUT_JSONL_PATH)
