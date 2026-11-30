#!/usr/bin/env python3
"""Emit residual-k budgets for k* in {1,5}; verify k*=3 matches existing CSV (no overwrite).

Ungated residual-k: QR-remove dense top-k* -> soft-support -> K=clip(ceil(K),1,300).
K selected on full-corpus dense. Writes k_budgets/per_query_k{1,5}.csv + SUMMARY.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

import numpy as np
import pandas as pd

ROOT = _REPO
WS = _REPO
B = WS / "benchmarkqed"
EMB = B / "embeddings"
OUT = WS / "archive" / "residual_k3" / "k_budgets"
OUT.mkdir(parents=True, exist_ok=True)

CORPORA = ["ap_news", "podcast", "ect_qa"]
QTYPES = ["data_local", "activity_local", "data_global", "activity_global"]
EXISTING_K3 = OUT / "per_query_k3.csv"


def support(c: np.ndarray) -> float:
    s = float(np.std(c))
    return float(np.exp((c - c.max()) / s).sum()) if s > 1e-10 else 1.0


def budget(k: float) -> int:
    return int(min(300, max(1, math.ceil(k)))) if np.isfinite(k) else 1


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def residual_ksup(D: np.ndarray, q: np.ndarray, order: np.ndarray, k: int) -> tuple[float, float]:
    c0 = D @ q
    k0 = support(c0)
    kk = min(k, len(order), D.shape[0])
    if kk <= 0:
        return k0, k0
    basis = D[order[:kk]].T
    Qb, _ = np.linalg.qr(basis, mode="reduced")
    coef = D @ Qb
    Dp = norm(D - coef @ Qb.T)
    return k0, support(Dp @ q)


def compute_for_kstar(kstar: int) -> pd.DataFrame:
    rows = []
    for corpus in CORPORA:
        D = norm(np.load(EMB / f"{corpus}_doc_emb.npy"))
        print(f"k*={kstar} {corpus} D={D.shape}", flush=True)
        for qtype in QTYPES:
            qpath = B / corpus / "queries" / f"{qtype}.json"
            epath = EMB / f"{corpus}_{qtype}_q_emb.npy"
            if not qpath.exists() or not epath.exists():
                print(f"  skip {corpus}/{qtype}: missing", flush=True)
                continue
            qs = json.loads(qpath.read_text(encoding="utf-8"))
            Q = norm(np.load(epath))
            assert len(qs) == len(Q), (corpus, qtype, len(qs), len(Q))
            for qobj, qe in zip(qs, Q):
                c = D @ qe
                order = np.argsort(-c)
                ksup0, ksup_r = residual_ksup(D, qe, order, kstar)
                scope = "local" if "local" in qtype else "global"
                rows.append(
                    dict(
                        corpus=corpus,
                        qtype=qtype,
                        scope=scope,
                        question_id=str(qobj["id"]),
                        ksup0=ksup0,
                        K0=budget(ksup0),
                        ksup_residual=ksup_r,
                        K=budget(ksup_r),
                        kstar=kstar,
                        top1=float(c[order[0]]),
                        top1_top10_gap=float(c[order[0]] - c[order[9]]),
                    )
                )
            print(f"  {qtype}: {len(qs)}", flush=True)
    return pd.DataFrame(rows)


def verify_k3(recomputed: pd.DataFrame) -> dict:
    """Compare recomputed k*=3 against existing per_query_k3.csv (mainline corpora only)."""
    if not EXISTING_K3.exists():
        return {"ok": False, "reason": "missing per_query_k3.csv"}
    old = pd.read_csv(EXISTING_K3)
    old["question_id"] = old["question_id"].astype(str)
    old = old[old.corpus.isin(CORPORA)].copy()
    new = recomputed.copy()
    new["question_id"] = new["question_id"].astype(str)
    m = old.merge(
        new,
        on=["corpus", "qtype", "question_id"],
        how="inner",
        suffixes=("_old", "_new"),
    )
    if len(m) == 0:
        return {"ok": False, "reason": "no overlap", "n_old": len(old), "n_new": len(new)}
    # existing uses K3 / ksup3
    k_old = m["K3"].astype(int)
    k_new = m["K"].astype(int)
    mismatch = int((k_old != k_new).sum())
    max_abs = int(np.abs(k_old - k_new).max()) if len(m) else -1
    return {
        "ok": mismatch == 0,
        "n_compared": int(len(m)),
        "n_mismatch": mismatch,
        "max_abs_diff": max_abs,
        "mean_K_old": float(k_old.mean()),
        "mean_K_new": float(k_new.mean()),
    }


def summarize_ablation(dfs: dict[int, pd.DataFrame]) -> str:
    lines = [
        "# Residual-k* sensitivity: K budgets (k* ∈ {1, 3, 5})",
        "",
        "Method: ungated residual-k — QR-remove dense top-k* directions → soft-support → "
        "`K=clip(ceil(K),1,300)`. K on full-corpus dense. Mainline remains **k*=3** "
        "(`per_query_k3.csv`); this ablation adds `per_query_k1.csv` / `per_query_k5.csv` "
        "without overwriting k3.",
        "",
        "## Per-corpus K stats",
        "",
        "| corpus | k* | n | mean_K | median_K | clip@300 rate | mean_ksup0 | mean_ksup_residual |",
        "|--------|----|---|--------|----------|---------------|------------|--------------------|",
    ]
    rows_csv = []
    for kstar in sorted(dfs.keys()):
        df = dfs[kstar]
        kcol = "K" if "K" in df.columns else "K3"
        kscol = "ksup_residual" if "ksup_residual" in df.columns else "ksup3"
        for corpus in CORPORA:
            g = df[df.corpus == corpus]
            if len(g) == 0:
                continue
            k = g[kcol]
            row = dict(
                corpus=corpus,
                kstar=kstar,
                n=len(k),
                mean_K=float(k.mean()),
                median_K=float(k.median()),
                clip300_rate=float((k >= 300).mean()),
                mean_ksup0=float(g["ksup0"].mean()),
                mean_ksup_residual=float(g[kscol].mean()),
            )
            rows_csv.append(row)
            lines.append(
                f"| {corpus} | {kstar} | {row['n']} | {row['mean_K']:.2f} | {row['median_K']:.1f} | "
                f"{row['clip300_rate']:.3f} | {row['mean_ksup0']:.2f} | {row['mean_ksup_residual']:.2f} |"
            )
        # ALL for this k*
        k = df[kcol]
        row = dict(
            corpus="ALL",
            kstar=kstar,
            n=len(k),
            mean_K=float(k.mean()),
            median_K=float(k.median()),
            clip300_rate=float((k >= 300).mean()),
            mean_ksup0=float(df["ksup0"].mean()),
            mean_ksup_residual=float(df[kscol].mean()),
        )
        rows_csv.append(row)
        lines.append(
            f"| ALL | {kstar} | {row['n']} | {row['mean_K']:.2f} | {row['median_K']:.1f} | "
            f"{row['clip300_rate']:.3f} | {row['mean_ksup0']:.2f} | {row['mean_ksup_residual']:.2f} |"
        )
    pd.DataFrame(rows_csv).to_csv(OUT / "SUMMARY_k_ablation.csv", index=False)
    lines.extend(["", f"Wrote `SUMMARY_k_ablation.csv` alongside this file.", ""])
    return "\n".join(lines)


def set_below_normal() -> None:
    try:
        import ctypes

        BELOW_NORMAL = 0x00004000
        ctypes.windll.kernel32.SetPriorityClass(  # type: ignore[attr-defined]
            ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL  # type: ignore[attr-defined]
        )
        print("process priority=BelowNormal", flush=True)
    except Exception as e:
        print(f"priority skip: {e}", flush=True)


def main():
    set_below_normal()
    t0 = time.time()
    dfs: dict[int, pd.DataFrame] = {}

    # Emit k*=1 and k*=5 (do not touch per_query_k3.csv)
    for kstar in (1, 5):
        df = compute_for_kstar(kstar)
        # also expose K1/K5 aliases for downstream convenience
        if kstar == 1:
            df = df.rename(columns={"K": "K1", "ksup_residual": "ksup1"})
            # keep generic K for summary helper — restore
            out = df.copy()
            out["K"] = out["K1"]
            out["ksup_residual"] = out["ksup1"]
            df.to_csv(OUT / "per_query_k1.csv", index=False)
            print(f"wrote per_query_k1.csv n={len(df)}", flush=True)
            dfs[1] = out
        else:
            df = df.rename(columns={"K": "K5", "ksup_residual": "ksup5"})
            out = df.copy()
            out["K"] = out["K5"]
            out["ksup_residual"] = out["ksup5"]
            df.to_csv(OUT / "per_query_k5.csv", index=False)
            print(f"wrote per_query_k5.csv n={len(df)}", flush=True)
            dfs[5] = out

    # Verify k*=3 vs existing (recompute only; do NOT overwrite)
    print("verifying k*=3 vs existing per_query_k3.csv ...", flush=True)
    df3 = compute_for_kstar(3)
    ver = verify_k3(df3)
    print(f"k3 verify: {ver}", flush=True)
    # Load existing k3 for summary (mainline corpora only)
    old3 = pd.read_csv(EXISTING_K3)
    old3 = old3[old3.corpus.isin(CORPORA)].copy()
    old3["K"] = old3["K3"]
    old3["ksup_residual"] = old3["ksup3"]
    dfs[3] = old3

    md = summarize_ablation(dfs)
    md += "\n## k*=3 verification (no overwrite)\n\n"
    md += f"```\n{json.dumps(ver, indent=2)}\n```\n"
    if not ver.get("ok"):
        md += "\n**WARNING:** recomputed k*=3 does not exactly match `per_query_k3.csv`. "
        md += "Mainline CSV left unchanged; investigate before AQ.\n"
    else:
        md += f"\nRecomputed k*=3 matches existing CSV on {ver['n_compared']} rows "
        md += f"(max |ΔK|={ver['max_abs_diff']}). Mainline untouched.\n"
    (OUT / "SUMMARY_k_ablation.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    print(f"DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
