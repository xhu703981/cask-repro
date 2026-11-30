# 实验记录：AP News（residual-k3 主线）

> 编写日期：2026-09-27（America/New_York）。内容依据工作区中的脚本、配置、SUMMARY 和 docs 整理，未做重算。路径都相对于 `C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\`。
> 共享协议见 `docs\EXPERIMENT_PROTOCOL_mainline.md`。

## 1. 语料来源与切块

- 来源：BenchmarkQED / GraphRAG 发布的 AP News 新闻语料（美国政治、健康、时事；见仓库根目录 `paper.tex`）。
- 切块：直接使用 GraphRAG 风格的 `data\ap_news\text_units.parquet`（项目约定 600 token 窗口、100 token 重叠）。据 parquet 复核：3,037 个 chunk，1,397 篇文档，token 总数 1,480,648，每块 `n_tokens` 中位数 600、最小 102、最大 600。
- 注：600/100 的约定此前只写在已删除的 UltraDomain `FROZEN_CONFIG.md` 中，本记录据 parquet 统计复核。

## 2. 嵌入

- 模型：`BAAI/bge-large-en-v1.5`（1024 维，归一化；查询加前缀 `"Represent this question for searching relevant passages: "`，文档不加）。
- 文件：`benchmarkqed\embeddings\ap_news_doc_emb.npy`，形状 (3037, 1024)；查询嵌入为 `benchmarkqed\embeddings\ap_news_{qtype}_q_emb.npy`。

## 3. 查询集

- 来源：已有 AutoQ 集 `data\ap_news\queries_200.csv`（每类 50 条）。由 `benchmarkqed\01_setup.py` 以 seed=42 每类抽 30 条，写入 `benchmarkqed\ap_news\queries\{data_local,activity_local,data_global,activity_global}.json`（字段为 `id,text,question_type,references`）。
- 共 120 条，local 60 / global 60；AQ 比较 n=120。

## 4. 答案生成流程与 API 路径

- 流程：全语料 dense（bge-large）top-350 → `BAAI/bge-reranker-v2-m3` 重排（`bge_m3_cache.json`，本语料键数：42,000（120 条查询 × 350））→ top-K 作为上下文。
- 生成：gemini-2.5-flash，temperature=0，max_tokens=8192，prompt 为 `"Based on the following context, answer the question. Be comprehensive and specific.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"`（所有方法相同）。
- token 口径：`context_tokens` 等于所选 chunk 的 `n_tokens` 之和。

| 产物 | 生成 API | 裁判 API |
|---|---|---|
| `residual_k3_rr` | Gemini 直连 `gemini-2.5-flash`（2026-09-22，`scripts\run_aq_residual_k3.py`） | — |
| `fixed_10/100/300_rr` | 复用更早一轮 AQ（answer_quality_rr）的答案，本工作区没有记录其生成路径 | 对 fixed 的裁判 v2 走 OpenRouter（`scripts\run_aq_ap_podcast_judge_v2.py`） |
| `matched_mean_rr`（K=100） | 与 fixed_100 答案完全相同 | OpenRouter |
| 四个动态 K 基线 | taguchi（358 条）、taa_k_top350（359 条）、surprise_top350 前 220 条走 OpenRouter `google/gemini-2.5-flash`；OpenRouter key 达到额度上限后，surprise_top350 余下 139 条和 self_route 全部走 Gemini 直连（`results\run_log_baselines_aq.txt`；这是三个语料合计的数字，逐条路由没有记录在答案 JSON 中） | taguchi 有 349 条走 Gemini 直连、10 条（ECT）走 OpenRouter；其余三个基线都走 OpenRouter |
| `residual_k0_rr` / `residual_k1_rr` / `residual_k5_rr` | OpenRouter | OpenRouter |

说明：用户说明中写的是“基线全部走 OpenRouter”，但运行日志显示基线生成实际混用了 OpenRouter 和 Gemini 直连（同为 gemini-2.5-flash），这里按日志如实记录。

## 5. residual-k3 方法（与总览一致）

- 在**全语料** dense 分数 `c = D q` 上计算 soft-support：`support(c) = Σ exp((c − max c)/std(c))`，得到 `K0 = clip(ceil(support), 1, 300)`。
- 对 dense top-3 文档向量做 thin QR，把语料投影到其正交补上并重新归一化，得到 D'；`K3 = clip(ceil(support(D' q)), 1, 300)`。
- K 只依据全语料 dense 分数选出；生成阶段统一为 dense top-350 → bge-reranker-v2-m3 → top-K3。
- 脚本：`scripts\compute_residual_k3_new.py`；输出：`k_budgets\per_query_k3.csv`（列 `corpus,qtype,scope,question_id,ksup0,K0,ksup3,K3,top1,top1_top10_gap`）。

## 6. 基线（原论文做法、保留、改动与原因）

详细论证见 `docs\EXPERIMENT_PROTOCOL_mainline.md` 第 6 节和 `docs\BASELINES_*.md`。所有基线只替换 K 选择器，检索、重排、生成和裁判全部与 residual 相同，超参数都用论文或上游默认值。

| 基线 | 原论文 | 保留 | 改动及原因 | 本语料 K |
|---|---|---|---|---|
| Taguchi Adaptive-k（arXiv 2506.08479） | 在每条查询的长上下文候选池上按最大相邻分数差截断，再多取 retrieve_more 个 | 最大间隙规则，`ignore_extreme=0.0`、`ignore_extreme_tail=0.1`、`retrieve_more=5` | 候选池改为**全语料** dense 分数，与 residual 的 K 选择池一致 | 平均 10.19，中位数 7（local 12.53 / global 7.85） |
| TAA-k（arXiv 2606.11907） | Kneedle 找拐点，再在窗口内做 GPD + Cramér–von Mises 截断 | 直接调用上游 `_knee_detection` 和 `evtCvmWindowTruncation`，默认参数 | K 选择池改为 **dense top-350**，因为全语料池 360/360 条都饱和在 K=300 | top-350：平均 29.55，中位数 26.5，触顶 2 条；全语料版 120/120 条为 300 |
| Surprise / TrueSurpriseTruncation（Bahri, arXiv 2010.09797） | 对分数尾部拟合 GPD，按 surprise 值是否超过 −log p 截断 | 上游默认 p=0.1、修剪 0.05/0.05、MIN_NOISE_RATIO=0.30、MIN_EXCESS_COUNT=5 | K 选择池改为 **dense top-350**，因为全语料池 360/360 条饱和在 300 | top-350：平均 166.88，中位数 180，没有触顶；全语料版全为 300 |
| Self-Route（arXiv 2407.16833） | 用检索 chunk 试答，“unanswerable” 则升级到长上下文 LLM 读全文 | 先试答再升级的路由规则（关键词 `unanswerable`） | 没有“全文”一档，改为两档 K∈{10,300}；路由调用约 6.4k token/查询，单独记在 `docs\COST_ACCOUNTING.md`，不计入主表 context_tokens | 升级率 0.550，平均 169.5（54 条为 10，66 条为 300） |

**放弃的基线**：
- AB-RAG：停在 85/360 条（全部是 AP News）。84/85 条以 budget_exhausted 停在 K=300，平均置信度 0.284，远低于 τ=0.6。把论文按小 K 校准的置信度信号拉伸到大 K 后发生漂移，结果等同于昂贵的 fixed-300（约 1.84M token/条）。
- DynamicRAG：本机约 8GB 显存装不下 7B/8B 模型。
- DPS：没有官方代码。
- Classifier-k / prompted LLM-K：已取消。

## 7. 公平性与评测

- 相同的地方：检索、dense top-350 候选池、bge 重排缓存、生成 prompt、模型族（gemini-2.5-flash, T=0）、裁判 prompt 和解析规则；**只有 K 选择器不同**。
- 已披露的不对称：K 选择池（residual/Taguchi 用全语料，TAA-k/surprise 用 top-350）；超参数都用论文默认值；Self-Route 路由 token 单独记账；API 路由混用（见第 4 节）。
- 裁判 v2（`results\JUDGE_PROMPT_V2.txt`）：四项标准，每对答案正反各判一次，两次方向一致才算胜，否则为 TIE；四项中至少 2 项胜且多于对方才判总体胜。winrate 计分 TIE=0.5。
- 统计：bootstrap 95% CI（对 fixed 比较 B=5000；对基线、消融、K0 比较 B=10000，seed=20260925），另做符号检验和 Wilcoxon（token）。非劣标准为 CI 下界 > 0.45，优越标准为 CI 下界 > 0.5。
- 裁判抽检：用 gpt-4o 复判 96 对，两个裁判都非 TIE 时方向一致 30/30；gpt-4o 偏向判 TIE（65/96）。本语料的抽检一致率见第 8 节。
- 不做 IR/召回主张：相关性标注只覆盖 top-350 池，而且可靠性不足。

## 8. 本语料关键结果（TIE=0.5）

**K3 预算**（`k_budgets\per_query_k3.csv`）：平均 99.72，中位数 98.5，触顶率 0；local 80.52 / global 118.92。K0 平均 106.74（local 40.51 / global 172.97）。AQ 集的平均 context token 为 55,919。

**对 fixed-K**（`results\SUMMARY_significance_v2.md`）

| vs | wr [95% CI] | W/L/T | 结论 | residual token / 基线 token | 节省 |
|---|---|---|---|---|---|
| fixed-10 | 0.721 [0.654, 0.783] | 69/16/35 | 优越 | 55,919 / 5,586 | −901% |
| fixed-100 | 0.471 [0.412, 0.533] | 23/30/67 | **未达非劣** | 55,919 / 55,592 | −0.6%（p=0.748） |
| fixed-300 | 0.592 [0.529, 0.654] | 42/20/58 | **优越** | 55,919 / 165,059 | **66.1%**（Wilcoxon p=1.97e-21） |
| matched-mean K=100 | 0.471 [0.413, 0.529] | 24/31/65 | 未达非劣 | 55,919 / 55,592 | — |

按 scope 分层对 fixed-300：global 0.583 [0.483, 0.675]（非劣），local 0.600 [0.517, 0.675]（非劣）。

**对动态 K 基线**（`results\SUMMARY_baselines_significance.md`，n=120）

| vs | residual wr [95% CI] | W/L/T | 符号检验 p | 基线平均 K | 基线 token | Δtok（residual − 基线） |
|---|---|---|---|---:|---:|---|
| Taguchi | 0.858 [0.800, 0.912] | 98/12/10 | 6.16e-18 | 10.2 | 5,499 | +50,420（residual 更贵） |
| TAA-k@top350 | 0.775 [0.717, 0.829] | 76/10/34 | 1.05e-13 | 29.6 | 16,335 | +39,584 |
| surprise@top350 | 0.617 [0.546, 0.683] | 53/25/42 | 0.0020 | 166.9 | 93,098 | −37,179（省 39.9%） |
| Self-Route | 0.592 [0.521, 0.662] | 50/28/42 | 0.0169 | 169.5 | 93,304 | −37,385（省 40.1%，未计路由 token） |

**k\* 消融**（`results\SUMMARY_k_ablation.md`）：k*=3 对 k*=1 wr 0.646 [0.579, 0.713]（56/21/43，token 差 −1,329，不显著）；k*=3 对 k*=5 wr 0.700 [0.633, 0.762]（66/18/36，token 差 +165，不显著）。K 均值：k1 102.07 / k3 99.72 / k5 99.69。

**K3 对 K0**（`results\k0_vs_k3\SUMMARY.md`）：wr(K3)=0.650 [0.583, 0.713]，55/19/46，符号检验 p=3.4e-5；平均 K 为 K3 99.7 / K0 106.6，token 差 −6.3%（不显著）。local：K3 80.5 对 K0 41.0，wr 0.625；global：K3 118.9 对 K0 172.2，wr 0.675，token 省 30.5%。可见残差修正把预算从 global 重新分配给了 local。

**混合流量**（`results\SUMMARY_mixture_v2.md`）：π_local ∈ {0.2, 0.5, 0.8} 时对 fixed-300 的 wr 分别为 0.587 / 0.592 / 0.597，都达到优越，token 节省 62%–70%。

**裁判抽检**：AP 抽 32 对，精确一致 53.1%，κ=0.308。

## 9. 产物路径

- 切块：`data\ap_news\text_units.parquet`
- 嵌入：`benchmarkqed\embeddings\ap_news_doc_emb.npy`、`ap_news_{data_local,activity_local,data_global,activity_global}_q_emb.npy`、`ap_news_calib.json`
- 查询：`benchmarkqed\ap_news\queries\*.json`
- K 表（取 `corpus==ap_news` 的行）：`k_budgets\per_query_k3.csv`、`per_query_k1.csv`、`per_query_k5.csv`、`per_query_taguchi.csv`、`per_query_taa_k_top350.csv`、`per_query_surprise_top350.csv`、`per_query_self_route.csv`；诊断用：`per_query_taa_k.csv`、`per_query_surprise.csv`
- 重排缓存：`bge_m3_cache.json`（键前缀 `ap_news|`）
- 答案：`results\answers\{residual_k3_rr,fixed_10_rr,fixed_100_rr,fixed_300_rr,matched_mean_rr,residual_k0_rr,residual_k1_rr,residual_k5_rr}\ap_news\`、`results\answers\baselines\{taguchi,taa_k_top350,surprise_top350,self_route}\ap_news\`
- 裁判结果：`results\judgments\ap_news__residual_k3_rr__vs__{fixed_10_rr,fixed_100_rr,fixed_300_rr,matched_mean_rr}__judge_v2.jsonl`、`results\judgments\baselines\ap_news__residual_k3_rr__vs__*__judge_v2.jsonl`、`results\judgments\k_ablation\ap_news__*`、`results\judgments\k0_vs_k3\ap_news__*`
- SUMMARY：`results\SUMMARY_significance_v2.md`、`SUMMARY_matched_mean_v2.md`、`SUMMARY_mixture_v2.md`、`SUMMARY_baselines_aq_judge_v2.md`、`SUMMARY_baselines_significance.md`、`SUMMARY_k_ablation.md`、`SUMMARY_judge_spotcheck.md`、`results\k0_vs_k3\SUMMARY.md`；K 汇总见 `k_budgets\SUMMARY_*.md`
- 逐查询对比表：`results\baselines_significance_paired.csv`、`results\k0_vs_k3\per_query_k0_vs_k3.csv`
- 放弃基线 AB-RAG 的部分产物（85 条，全部来自 AP）：`k_budgets\per_query_ab_rag.csv`、`results\answers\ab_rag\ap_news\`、`results\ab_rag_traces\`；按论文默认 K15 运行的归档：`k_budgets\archive_paper_default_K15\`、`results\answers\ab_rag_paper_default_K15\`
- 旧 IR 表（不作主张）：`ir_baselines_20260925\`

## 10. 已知问题与注意事项

- K0 对 K3、k* 消融存在生成路径混杂：AP 的 K3 答案走 Gemini 直连（2026-09-22），K0/K1/K5 答案走 OpenRouter（同一模型、同一 prompt、T=0）。近预算对照（三语料合计 |K3−K0|≤5，n=20）中 wr(K3)=0.425，没有看到路径带来的优势，但样本小。
- 裁判 v2 prompt 开头写的是“company earnings-call transcripts / documents”，这段话在 AP News 上也原样使用，写论文时需要披露或修正。
- 基线答案的生成路由混用了 OpenRouter 和 Gemini 直连（同一模型），见第 4 节。
- AP 的 matched-mean（K=100）与 fixed-100 使用同一批答案，所以两个比较实际相同。
- AP 对 fixed-100 未达非劣，而且 token 与 fixed-100 基本相同，说明 AP 上的收益主要来自相对 fixed-300 省 token，而不是超过同等预算的固定 K。
