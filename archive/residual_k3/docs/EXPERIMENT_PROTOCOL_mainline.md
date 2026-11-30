# residual-k3 主线实验协议总览（AP News / Podcast / ECT-QA）

> 编写日期：2026-09-27（America/New_York）。本文件是三个主线语料共享的实验协议总览；每个语料的具体数字和产物路径见各自的记录文件：
> - `benchmarkqed\ap_news\EXPERIMENT_RECORD.md`
> - `benchmarkqed\podcast\EXPERIMENT_RECORD.md`
> - `benchmarkqed\ect_qa\EXPERIMENT_RECORD.md`
>
> 结果目录 `results\` 没有按语料拆分顶层目录（答案按 `answers\<method>\<corpus>\` 存放，SUMMARY 按实验合并存放），所以逐语料记录放在 `benchmarkqed\<corpus>\` 下，与该语料的查询包放在一起。
> 本文所有数字都抄自工作区中的脚本、配置和 SUMMARY 文件，未做重算。路径都相对于 `C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\`，另有说明的除外。

## 1. 论文范围

论文只使用三个主线语料：AP News、Podcast、ECT-QA。MultiHop-RAG 和 UltraDomain-CS 已按用户决定移出，相关产物已于 2026-09-27 删除（清单见 `docs\CLEANUP_2026-09-27.md`）。

## 2. 语料与切块

| 语料 | 来源 | 切块 | 文档数 | chunk 数 | chunk token 总数 |
|---|---|---|---:|---:|---:|
| AP News | BenchmarkQED / GraphRAG 的 AP News 新闻语料（美国政治、健康、时事，见仓库根目录 `paper.tex`） | 沿用 GraphRAG 风格 `text_units.parquet`（项目约定 600 token 窗口、100 token 重叠；parquet 中 `n_tokens` 中位数 600、最大 600） | 1,397 | 3,037 | 1,480,648 |
| Podcast | *Behind the Tech with Kevin Scott* 60 期访谈转写（`paper.tex`） | 同上，GraphRAG 风格 600/100（parquet 中 `n_tokens` 中位数 618、最大 623，说明计数所用分词器与 cl100k 略有差异） | 60 | 1,829 | 1,116,090 |
| ECT-QA | ECT-QA（arXiv 2510.13590）：24 家上市公司 2020–2024 年共 480 份财报电话会议转写（`data\_raw\ect_qa\README.md`） | `scripts\ingest_mhrag_ect.py`（仓库根目录）：每份转写前加 Company/Sector/Period/Split/URL 头，使用 tiktoken `cl100k_base` 切成 600 token 窗口，**不重叠**；不足 100 token 的尾块并入前一块或丢弃 | 480 | 3,148 | 1,782,860 |

- 嵌入模型：`BAAI/bge-large-en-v1.5`（本地 `tmp\bge-large-en-v1.5`），维度 1024，归一化。文档不加指令；查询加 `"Represent this question for searching relevant passages: "`（`benchmarkqed\02_embed_calibrate.py`、`scripts\embed_new_corpora.py`、`scripts\embed_new_queries.py`）。
- 嵌入文件：`benchmarkqed\embeddings\{corpus}_doc_emb.npy`，形状分别为 (3037,1024)、(1829,1024)、(3148,1024)；查询嵌入为 `{corpus}_{qtype}_q_emb.npy`。

## 3. 查询集（AutoQ，4 类 × 30）

- 每个语料使用 BenchmarkQED AutoQ 格式的查询，四类各 30 条：`data_local`、`activity_local`、`data_global`、`activity_global`，共 120 条。`scope` 由 qtype 推出（`*_local` 为 local，`*_global` 为 global）。
- AP News：取自已有 AutoQ 集 `data\ap_news\queries_200.csv`（每类 50 条），由 `benchmarkqed\01_setup.py` 以 seed=42 每类抽 30 条，写入 `benchmarkqed\ap_news\queries\*.json`。
- Podcast 主线包：同样来自 `data\podcast\queries_200_autoq.csv`，每类抽 30 条，写入 `benchmarkqed\podcast\queries\*.json`。另有一个**诊断包** `benchmarkqed\podcast\autoq_full_filtered\queries\`（120 条），它由新的 AutoQ 运行生成，再经 `scripts\autoq_podcast_strengthen_filter.py` 做 LLM 改写并按 K0 footprint 保留两端样本。因为筛选用到了 K0 统计量，它只作诊断，不进入主表。
- ECT-QA：由 benchmark_qed AutoQ 在 `benchmarkqed\ect_qa\input\text_units.csv` 上重新生成（`benchmarkqed\ect_qa\settings_autoq.yaml`：`gpt-4o-mini` 负责生成，`text-embedding-3-small` 负责聚类，AutoQ 内部按 `o200k_base` 600/100 切块，20 个簇 × 每簇 10 个样本，seed 42，每类 30 条，oversample 2.0）。ECT-QA 自带的原生问题（`data\ect_qa\native_questions.json`）没有使用。
- Podcast 有 1 条查询（`activity_global` / `984197d5-64f0-4d42-9403-990bcac0d9a9`）不在 bge 重排缓存中，因此没有 residual 答案。所有 AQ 比较的 n 为 359（AP 120、Podcast 119、ECT 120），K 表仍是 360 行。

## 4. 答案生成流程（所有方法共用）

1. 用全语料 dense cosine（bge-large）取 top-350。
2. 用 `BAAI/bge-reranker-v2-m3` 对这 350 个候选重排；分数缓存在 `bge_m3_cache.json` 中，键为 `corpus|qtype|question_id|chunk_idx`，主线共 125,650 个键。
3. 按方法给出的 K 取重排后的 top-K 作为上下文。
4. 生成模型为 gemini-2.5-flash，temperature=0，max_tokens=8192，所有方法共用同一个 prompt：
   `"Based on the following context, answer the question. Be comprehensive and specific.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"`
5. token 口径：`context_tokens` 等于所选 chunk 的 `n_tokens` 之和，不含 prompt 模板和输出。

**API 路径（按产物记录；同一模型，不同路由）**

| 产物 | 生成路径 | 依据 |
|---|---|---|
| AP / Podcast `residual_k3_rr` | Gemini 直连 `gemini-2.5-flash`（2026-09-22，`scripts\run_aq_residual_k3.py`，base_url=generativelanguage.googleapis.com） | 脚本；`results\k0_vs_k3\SUMMARY.md` 的 provenance 说明 |
| AP / Podcast `fixed_10/100/300_rr` | 复用更早一轮 AQ（`answer_quality_rr`）的答案；本工作区脚本没有记录其生成路径 | `run_aq_residual_k3.py` 的 docstring |
| ECT `residual_k3_rr` 和 `fixed_*_rr` | OpenRouter `google/gemini-2.5-flash`（`scripts\run_aq_ect_residual_vs_fixed.py`） | 脚本 |
| `matched_mean_rr`（Podcast K=69、ECT K=141；AP K=100，直接复用 fixed_100 答案） | OpenRouter（`scripts\run_aq_matched_budget.py`） | 脚本 |
| 四个动态 K 基线（`results\answers\baselines\`） | 第一轮运行用 OpenRouter `google/gemini-2.5-flash` 生成 taguchi 的 358 条、taa_k_top350 的 359 条、surprise_top350 的前 220 条；OpenRouter key 达到额度上限（403）后，改用 Gemini 直连生成 surprise_top350 余下的 139 条和 self_route 全部 359 条（taguchi 的 1 条来自 smoke） | `results\run_log_baselines_aq.txt` |
| `residual_k0_rr`、`residual_k1_rr`、`residual_k5_rr` | OpenRouter `google/gemini-2.5-flash` | `results\k0_vs_k3\SUMMARY.md`、`results\run_log_k_ablation.txt` |

注意：用户的任务说明写的是“基线全部走 OpenRouter”，但日志显示基线生成实际是 OpenRouter 和 Gemini 直连混用（同为 gemini-2.5-flash）。本文按日志如实记录。

## 5. residual-k3 方法

对每条查询 q（`scripts\compute_residual_k3_new.py`、`METHOD.md`）：

1. 在**全语料**上计算 dense 分数 `c = D q`，并按降序排列。
2. soft-support：`support(c) = Σ exp((c − max c) / std(c))`；`K0 = clip(ceil(support(c)), 1, 300)`。
3. 取 dense top-k*（k*=3）文档向量做 thin QR，把整个语料矩阵投影到其正交补上，再逐行重新归一化得到 D'。
4. `K3 = clip(ceil(support(D' q)), 1, 300)`。
5. 生成阶段按第 4 节执行（dense top-350 → bge 重排 → top-K3）。

K 的选择只依赖全语料 dense 分数，复杂度为 O(N·d·k*)。输出文件为 `k_budgets\per_query_k3.csv`，列为 `corpus,qtype,scope,question_id,ksup0,K0,ksup3,K3,top1,top1_top10_gap`。

## 6. 基线：原论文做法、保留、改动与原因

所有动态 K 基线都只替换“K 选择器”。检索、重排、生成 prompt 和模型、裁判全部与 residual 相同。超参数一律使用论文或上游代码的默认值，没有按语料调参。

### 6.1 Taguchi Adaptive-k（arXiv 2506.08479，EMNLP 2025）
- **原论文**：对每条查询的长上下文候选池（HELMET 版 NQ/TriviaQA/HotpotQA，约 1k 段落/查询；HoloBench）按相似度降序排列，在最大相邻分数差处截断，再多取 `retrieve_more` 个段落。
- **保留**：沿用最大间隙规则和默认参数 `ignore_extreme=0.0`、`ignore_extreme_tail=0.1`、`retrieve_more=5`；`K = clip(raw_threshold_index + 1 + 5, 1, 300)`。代码复用 `benchmarkqed\136_taguchi_adaptive_k_retrieve_answer.py`（`scripts\compute_taguchi_k.py`）。
- **改动**：候选池换成我们的**全语料** dense 分数（N≈1.8k–3.1k），与 residual 的 K 选择池一致；上下文走统一流程。
- **结果形态**：平均 K≈8.7（AP 10.19 / Podcast 7.82 / ECT 8.17），明显偏浅（`k_budgets\SUMMARY_taguchi.md`）。

### 6.2 TAA-k（arXiv 2606.11907，ECML PKDD 2026；上游 `work\taa-k`，MIT）
- **原论文**：在每条查询的候选池（Wikipedia 片段，WebQuestions/2WikiMultiHopQA/MuSiQue）上先用 Kneedle 找拐点，再在 `±sqrt(n·log10 n)` 窗口内拟合 GPD 并用 Cramér–von Mises 统计量选截断点。
- **保留**：直接调用上游 `_knee_detection` 和 `evtCvmWindowTruncation`，参数用默认值；`K = clip(raw_topn, 1, 300)`（`scripts\taa_k_adapter.py`）。
- **改动**：K 选择池改为 **dense top-350**。原因是全语料池上 360/360 条查询都在 K=300 处饱和（Kneedle 拐点落在长尾深处，`k_budgets\SUMMARY_taa_k.md`），这样的基线等价于 fixed-300，没有信息量。top-350 版平均 K=30.9，只有 8/360 条触顶（`SUMMARY_taa_k_top350.md`）。
- 全语料版 `per_query_taa_k.csv` 作为诊断保留。

### 6.3 Surprise / TrueSurpriseTruncation（Bahri et al., arXiv 2010.09797；实现取自 TAA-k 套件 `work\taa-k\surprise.py`）
- **原论文**：对排序列表的分数尾部拟合 GPD 噪声模型，把每个分数换算成 surprise 值 `−log(1 − GPD_cdf)`，只保留 surprise 超过 `−log p` 的前缀。原论文实验在 Robust04 等 IR 排序列表和 kNN 上进行。
- **保留**：上游默认参数 `p=0.1`、左右修剪 0.05/0.05、`MIN_NOISE_RATIO=0.30`、`MIN_EXCESS_COUNT=5`、`MIN_TOPN=0`；`K = clip(topn, 1, 300)`（`scripts\surprise_adapter.py`）。
- **改动**：K 选择池同样改为 **dense top-350**，原因是全语料池上 360/360 条饱和在 300（`SUMMARY_surprise.md`）。top-350 版平均 K=169.1，没有触顶（`SUMMARY_surprise_top350.md`）。
- 说明：`docs\BASELINES_surprise.md` 早先写的是“全语料优先”。由于全语料版完全退化，最终 AQ 使用的是 `per_query_surprise_top350.csv`（`scripts\run_aq_baselines.py`）。

### 6.4 Self-Route（Li et al., arXiv 2407.16833，EMNLP 2024 Industry）
- **原论文**：先用检索到的 chunk 让 LLM 作答或声明 “unanswerable”，可答就走 RAG，不可答就把全文交给长上下文 LLM（LongBench / ∞Bench）。
- **保留**：采用同样的“先试答、不可答则升级”路由，判定规则为 seed 回答中是否出现 `unanswerable`；参考上游 `work\taa-k\Self-Route.py`（`scripts\self_route_adapter.py`）。
- **改动**：没有“全文长上下文”这一档，改成两档 K ∈ {10, 300}：seed 用统一流程下的 top-10；升级后用 top-300，再在该 K 下生成最终答案。路由调用使用 OpenRouter `google/gemini-2.5-flash`。
- **成本**：路由调用平均约 6,378 token/查询（总计约 2.30M），**单独记录**在 `docs\COST_ACCOUNTING.md`，没有并入主表的 `context_tokens`；论文如需报告总成本，按 route_total_tokens + context_tokens 计算。整体升级率 0.653，平均 K=199.3（`k_budgets\SUMMARY_self_route.md`）。

### 6.5 放弃的基线
- **AB-RAG**（Kamthan, arXiv 2606.29090）：按项目尺度的加深计划运行（K0=10、k_step=50、T_max=9、上限 300；τ=0.6、α/β/γ=0.7/0.05/0.25、n=3 self-consistency 保持论文值），在 85/360 条（全部是 AP News）时停止。85 条中有 84 条以 `budget_exhausted` 停在 K=300，平均 final_conf=0.284，远低于 τ=0.6。论文的置信度信号是按短答案、小 K（5/10/15）校准的，拉伸到我们的长答案和大 K 后发生漂移，结果表现为“昂贵的 fixed-300”：平均每条约 1.84M token、约 5,700 秒。部分产物位于 `k_budgets\per_query_ab_rag.csv`、`results\answers\ab_rag\`、`results\ab_rag_traces\`，说明见 `docs\BASELINES_ab_rag.md`。
- **DynamicRAG**（arXiv 2505.07233）：需要 7B/8B 模型（官方 vLLM TP=8）。本机 RTX 5070 只有约 8GB 显存，无法运行，只保留了 stub（`docs\BASELINES_dynamicrag_k.md`）。
- **DPS**（Dynamic Passage Selector, arXiv 2508.09497）：没有官方代码，未复现。
- **Classifier-k / prompted LLM-K**：Classifier-k 没有发布权重（`docs\BASELINES_ab_rag.md` 写的是“deferred”），之后与 prompted LLM-K 一并取消。

## 7. 公平性原则与已披露的不对称

- 相同的地方：检索（bge-large dense）、候选池（dense top-350）、重排（bge-reranker-v2-m3，同一缓存）、生成 prompt、模型族（gemini-2.5-flash, T=0）、裁判 prompt 和解析规则。**唯一的变量是 K 选择器。**
- 已披露的不对称：
  1. K 选择池：residual-k3 和 Taguchi 用全语料，TAA-k 和 surprise 用 top-350（原因是全语料饱和，见 6.2、6.3）；
  2. 基线超参数都用论文或上游默认值，没有调参；
  3. Self-Route 的路由 token 单独记账；
  4. 生成和裁判的 API 路由混用（Gemini 直连与 OpenRouter，同一模型），详见第 4、8 节。
- **裁判 v2**（`results\JUDGE_PROMPT_V2.txt`、`scripts\judge_v2.py`）：比较四项标准（comprehensiveness / diversity / empowerment / relevance），不带 Prefer-TIE 偏置。每对答案正反各判一次；某项标准只有两次方向一致才算胜，否则算 TIE。四项中至少 2 项胜且多于对方才判总体胜，否则为 TIE。winrate 计分：胜=1、TIE=0.5、负=0。
- 裁判路由：AP/Podcast 对 fixed、ECT 对 fixed、matched-mean、k 消融、K0 对 K3 都走 OpenRouter `google/gemini-2.5-flash`。基线比较中，taguchi 有 349 条用 Gemini 直连、10 条（ECT）用 OpenRouter；其余三个基线全部走 OpenRouter（`results\SUMMARY_baselines_aq_judge_v2.md`）。
- 统计：bootstrap 95% CI（对 fixed 比较 B=5000；对基线、k 消融、K0 对 K3 比较 B=10000，seed=20260925）；对非 TIE 对做符号检验；成对 token 差用 Wilcoxon 检验。预先设定的非劣标准为 wr 的 CI 下界 > 0.45，优越标准为 CI 下界 > 0.5。
- **裁判抽检**（`results\SUMMARY_judge_spotcheck.md`）：用 gpt-4o 作为备用裁判，prompt 和双向协议完全相同，按语料 × 基线分层抽样 96 对。精确一致率 60.4%（κ=0.402）；两个裁判都给出非 TIE 时，方向一致率为 **30/30**；gpt-4o 明显偏向判 TIE（65/96，gemini 为 29/96）。
- **不做 IR/召回主张**：`ir_baselines_20260925\` 的 P/R/F1 只基于 top-350 池内的 LLM 相关性标注，不是全语料 qrels，而且标注可靠性不足，所以论文不据此下召回结论。

## 8. 已知问题与注意事项

1. **K0 对 K3、k* 消融中的生成路径混杂**：AP/Podcast 的 K3 答案（2026-09-22）走 Gemini 直连，K0/K1/K5 答案走 OpenRouter（同一模型、同一 prompt、T=0）。`results\k0_vs_k3\SUMMARY.md` 做了近预算对照：|K3−K0|≤5 的 20 对中 wr(K3)=0.425，没有看到“旧 K3 答案因生成路径占优”的迹象，但样本很小。ECT 两边都走 OpenRouter，不受这一混杂影响。
2. **基线生成的路由混用**：见第 4 节，surprise_top350 的 139 条和 self_route 全部答案走 Gemini 直连，其余走 OpenRouter。
3. **Podcast n=359**：1 条 Podcast 查询没有 bge 缓存，因此没有 residual 答案，所有 AQ 比较都去掉了这一条。Self-Route 的 K 表中该条使用了 dense 回退。
4. **裁判 v2 prompt 的措辞**：`JUDGE_PROMPT_V2` 开头写的是“a corpus of company earnings-call transcripts / documents”，而这段话在 AP 和 Podcast 上也原样使用。评分规则本身与语料无关，但写论文时应披露或修正这一点。
5. **Podcast 的 local/global 深度差很弱甚至反向**（K3 local 69.4 / global 68.8），平均 K 偏低，对 fixed-100/300 未达到非劣（见 `analysis\PODCAST_FAILURE_ANALYSIS.md`）。
6. AP 的 matched-mean（K=100）直接复用 fixed_100 答案，所以 matched 与 fixed_100 两个比较实际相同。
7. 早期的 v1 裁判（Prefer-TIE）结果（如 `results\SUMMARY_ect.md`，ECT 上几乎全为 TIE）已被 v2 取代，不作为主结果。

## 9. 汇总结果（全部 359 条，TIE=0.5）

| 对比 | residual wr [95% CI] | W/L/T | residual 平均 token | 基线平均 token |
|---|---|---|---:|---:|
| vs Taguchi | 0.887 [0.858, 0.915] | 299/21/39 | 60,532 | 5,062 |
| vs TAA-k@top350 | 0.748 [0.714, 0.781] | 208/30/121 | 60,532 | 18,235 |
| vs surprise@top350 | 0.595 [0.556, 0.635] | 146/78/135 | 60,532 | 99,128 |
| vs Self-Route | 0.585 [0.545, 0.624] | 143/82/134 | 60,532 | 116,930（不含约 6.4k 路由 token） |
| k*=3 vs k*=1 | 0.634 [0.597, 0.670] | 149/53/157 | 60,532 | 58,556 |
| k*=3 vs k*=5 | 0.648 [0.611, 0.684] | 159/53/147 | 60,532 | 60,007 |
| K3 vs K0 | 0.632 [0.596, 0.669] | 149/54/156 | 60,532 | 61,395 |

来源：`results\SUMMARY_baselines_significance.md`、`results\SUMMARY_k_ablation.md`、`results\k0_vs_k3\SUMMARY.md`。逐语料结果见各语料的记录文件。

## 10. 主要产物路径

- K 表：`k_budgets\per_query_k3.csv`（主线）、`per_query_k1.csv`、`per_query_k5.csv`、`per_query_taguchi.csv`、`per_query_taa_k_top350.csv`、`per_query_surprise_top350.csv`、`per_query_self_route.csv`；诊断用：`per_query_taa_k.csv`、`per_query_surprise.csv`；放弃的基线：`per_query_ab_rag.csv`
- 重排缓存：`bge_m3_cache.json`
- 答案：`results\answers\{residual_k3_rr,fixed_10_rr,fixed_100_rr,fixed_300_rr,matched_mean_rr,residual_k0_rr,residual_k1_rr,residual_k5_rr}\<corpus>\`、`results\answers\baselines\{taguchi,taa_k_top350,surprise_top350,self_route}\<corpus>\`
- 裁判结果：`results\judgments\*.jsonl`（对 fixed、matched）、`results\judgments\baselines\`、`results\judgments\k_ablation\`、`results\judgments\k0_vs_k3\`、`results\judgments\judge_spotcheck_gpt-4o\`
- SUMMARY：`results\SUMMARY_ap_podcast_v2.md`、`SUMMARY_ect_residual_k3_v2.md`、`SUMMARY_significance_v2.md`、`SUMMARY_matched_mean_v2.md`、`SUMMARY_mixture_v2.md`、`SUMMARY_baselines_aq_judge_v2.md`、`SUMMARY_baselines_significance.md`、`SUMMARY_k_ablation.md`、`SUMMARY_judge_spotcheck.md`、`results\k0_vs_k3\SUMMARY.md`、`results\podcast_autoq_full_filtered\SUMMARY.md`
- 文档：`docs\BASELINES_*.md`、`docs\COST_ACCOUNTING.md`、`METHOD.md`、`paper\DRAFT_residual_k3.md`
- 脚本：`scripts\compute_residual_k3_new.py`、`compute_residual_k_ablation.py`、`compute_taguchi_k.py`、`taa_k_adapter.py`、`surprise_adapter.py`、`self_route_adapter.py`、`run_aq_residual_k3.py`、`run_aq_ect_residual_vs_fixed.py`、`run_aq_ap_podcast_judge_v2.py`、`run_aq_ect_residual_k3_judge_v2.py`、`run_aq_matched_budget.py`、`run_aq_baselines.py`、`run_baselines_significance.py`、`run_significance_v2.py`、`run_mixture_eval_v2.py`、`run_aq_k_ablation.py`、`run_aq_k0_vs_k3.py`、`run_judge_spotcheck.py`、`judge_v2.py`
