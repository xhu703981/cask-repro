import requests
import json

url = "enter your url"

def _knee_detection(scores, min_topn=1):
    n = len(scores)
    if n == 0:
        return 0
    if n <= min_topn:
        return n

    # Normalize x to [0, 1]
    xs = [i / (n - 1) for i in range(n)]
    s0, s1 = scores[0], scores[-1]
    if s0 == s1:
        return max(min_topn, 1) 

    # Normalize y to [0, 1]
    ys = [(s - s1) / (s0 - s1) for s in scores]

    # Kneedle: pick the max-diff knee point
    diffs = [y - (1-x) for x, y in zip(xs, ys)]
    knee_idx = max(range(n), key=lambda i: diffs[i])

    topn = knee_idx + 1
    if topn < min_topn:
        topn = min_topn
    return topn

def _maxdiff_topn(scores, min_topn=1):
    n = len(scores)
    if n == 0:
        return 0
    if n <= min_topn:
        return n

    # Find the largest adjacent drop
    max_drop = None
    knee_idx = 0
    for i in range(n - 1):
        drop = scores[i] - scores[i + 1]
        if max_drop is None or drop > max_drop:
            max_drop = drop
            knee_idx = i

    topn = knee_idx + 1
    if topn < min_topn:
        topn = min_topn
    return topn


def reranker(documents, query, top_n=16, max_top_n=64, min_top_n=5, use_kneedle=True):

    req_topn = max_top_n if use_kneedle else top_n

    payload = json.dumps({
        "model": "bailian-qwen3-rerank",
        "query": query,
        "return_documents": True,
        "top_n": req_topn,
        "documents": documents
    })
    headers = {
        "Authorization": "",
        "Content-Type": "application/json"
    }

    response = requests.request("POST", url, headers=headers, data=payload).json()
    items = response.get("results", [])

    items.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)

    scores = [float(it.get("relevance_score", 0.0)) for it in items]

    if use_kneedle:
        k_topn = _knee_detection(scores, min_topn=min_top_n)
        top_n = min(k_topn, req_topn)

    texts = []
    for it in items[:top_n]:
        text = it.get("document", {}).get("text", "")
        if text:
            texts.append(text)
    return texts