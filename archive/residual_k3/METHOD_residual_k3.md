# Method card: ungated residual-k3

**Claim.** Fixed-K forces a bad tradeoff (weak on global queries or wasteful on local). Residual-k3 assigns depth per query so quality stays competitive with a deep fixed budget while using fewer tokens on average. Primary evaluation is non-inferior quality + significant token savings (esp. vs fixed-300), stratified by local/global — not "beat every fixed baseline winrate."

**Algorithm (per query).**
1. Dense scores `c = D q`; order by descending cosine.
2. Soft-support `K0 = support(c)` with `support(c) = sum exp((c - max(c)) / std(c))`.
3. Thin QR on top-`k*=3` doc vectors; project corpus onto orthogonal complement; renormalize → `D'`.
4. `K3 = clip(ceil(support(D' q)), 1, 300)`.
5. Rerank dense top-350 with bge-reranker-v2-m3; feed top-`K3` chunks to the generator.

**Complexity.** K selection is `O(N d k*)` with `k*=3` → `O(Nd)` (same order as one dense pass). End-to-end dominated by reranker + LLM.

**Time complexity note:** see chat 2026-09-24.
