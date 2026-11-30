# 实验记录：Podcast（residual-k3 主线）

> 编写日期：2026-09-27（America/New_York）。内容依据工作区中的脚本、配置、SUMMARY 和 docs 整理，未做重算。路径都相对于 `C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\`。
> 共享协议见 `docs\EXPERIMENT_PROTOCOL_mainline.md`。

## 1. 语料来源与切块

- 来源：*Behind the Tech with Kevin Scott* 播客 60 期访谈转写（见仓库根目录 `paper.tex`），属于 BenchmarkQED / GraphRAG 的 Podcast 语料。
- 切块：直接使用 GraphRAG 风格的 `data\podcast\text_units.parquet`（项目约定 600 token 窗口、100 token 重叠）。据 parquet 复核：1,829 个 chunk，60 篇文档，token 总数 1,116,090，每块 `n_tokens` 中位数 618、最小 125、最大 623（计数所用分词器与 cl100k 略有差异）。
- 注：600/100 的约定此前只写在已删除的 UltraDomain `FROZEN_CONFIG.md` 中，本记录据 parquet 统计复核。

## 2. 嵌入

- 模型：`BAAI/bge-large-en-v1.5`（1024 维，归一化；查询加前缀 `"Represent this question for searching relevant passages: "`，文档不加）。
- 文件：`benchmarkqed\embeddings\podcast_doc_emb.npy`，形状 (1829, 1024)；查询嵌入为 `benchmarkqed\embeddings\podcast_{qtype}_q_emb.npy`。

## 3. 查询集

- **主线包**：来自已有 AutoQ 集 `data\podcast\queries_200_autoq.csv`（每类 50 条）。由 `benchmarkqed\01_setup.py` 以 seed=42 每类抽 30 条，写入 `benchmarkqed\podcast\queries\*.json`，共 120 条（local 60 / global 60）。
- 缺失的 1 条：`activity_global` / `984197d5-64f0-4d42-9403-990bcac0d9a9` 不在 bge 重排缓存中，因此没有 residual 答案。所有 AQ 比较中 Podcast 的 n=119（activity_global 为 29 条），三语料合计 n=359。Self-Route 的 K 表中该条使用了 dense top-10 回退。
- **诊断包** `benchmarkqed\podcast\autoq_full_filtered\queries\`（120 条，30×4）：由新的 AutoQ 运行生成（`settings_autoq_full.yaml`：gpt-4o-mini，oversample 3.0，5 个 persona × 4 个任务，seed 20260925），再经 `scripts\autoq_podcast_strengthen_filter.py` 做 LLM 改写（强化 local/global 区分），并按 **K0 footprint** 保留两端样本。因为筛选用到了与方法相关的 K0 统计量，这个包只作诊断，不进入主表。pilot 阶段的产物在 `autoq_pilot_raw\`、`autoq_pilot_filtered\`、`autoq_full_raw\` 中。

## 4. 答案生成流程与 API 路径

- 流程：全语料 dense（bge-large）top-350 → `BAAI/bge-reranker-v2-m3` 重排（`bge_m3_cache.json`，本语料键数：41,650（119 条查询 × 350；缺 1 条））→ top-K 作为上下文。
- 生成：gemini-2.5-flash，temperature=0，max_tokens=8192，prompt 为 `"Based on the following context, answer the question. Be comprehensive and specific.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"`（所有方法相同）。
- token 口径：`context_tokens` 等于所选 chunk 的 `n_tokens` 之和。

| 产物 | 生成 API | 裁判 API |
|---|---|---|
| `residual_k3_rr` | Gemini 直连 `gemini-2.5-flash`（2026-09-22，`scripts\run_aq_residual_k3.py`） | — |
| `fixed_10/100/300_rr` | 复用更早一轮 AQ（answer_quality_rr）的答案，本工作区没有记录其生成路径 | 对 fixed 的裁判 v2 走 OpenRouter（`scripts\run_aq_ap_podcast_judge_v2.py`） |
| `matched_mean_rr`（K=69） | OpenRouter（`scripts\run_aq_matched_budget.py`） | OpenRouter |
| 诊断包 autoq_full_filtered 的全部答案 | OpenRouter（`scripts\run_podcast_autoq_full_aq_pipeline.py`） | OpenRouter |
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
| Taguchi Adaptive-k（arXiv 2506.08479） | 在每条查询的长上下文候选池上按最大相邻分数差截断，再多取 retrieve_more 个 | 最大间隙规则，`ignore_extreme=0.0`、`ignore_extreme_tail=0.1`、`retrieve_more=5` | 候选池改为**全语料** dense 分数，与 residual 的 K 选择池一致 | 平均 7.82，中位数 7（local 7.58 / global 8.05） |
| TAA-k（arXiv 2606.11907） | Kneedle 找拐点，再在窗口内做 GPD + Cramér–von Mises 截断 | 直接调用上游 `_knee_detection` 和 `evtCvmWindowTruncation`，默认参数 | K 选择池改为 **dense top-350**，因为全语料池 360/360 条都饱和在 K=300 | top-350：平均 35.00，中位数 27，触顶 4 条；全语料版 120/120 条为 300 |
| Surprise / TrueSurpriseTruncation（Bahri, arXiv 2010.09797） | 对分数尾部拟合 GPD，按 surprise 值是否超过 −log p 截断 | 上游默认 p=0.1、修剪 0.05/0.05、MIN_NOISE_RATIO=0.30、MIN_EXCESS_COUNT=5 | K 选择池改为 **dense top-350**，因为全语料池 360/360 条饱和在 300 | top-350：平均 162.93，中位数 178.5，没有触顶；全语料版全为 300 |
| Self-Route（arXiv 2407.16833） | 用检索 chunk 试答，“unanswerable” 则升级到长上下文 LLM 读全文 | 先试答再升级的路由规则（关键词 `unanswerable`） | 没有“全文”一档，改为两档 K∈{10,300}；路由调用约 6.4k token/查询，单独记在 `docs\COST_ACCOUNTING.md`，不计入主表 context_tokens | 升级率 0.708，平均 215.4（35 条为 10，85 条为 300） |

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

**K3 预算**：K 表中 120 条的平均为 69.10，中位数 66.5，触顶率 0；local 69.42 / global 68.78（**local/global 深度差很弱甚至反向**）。K0 平均 93.43（local 67.90 / global 118.97）。AQ 集（119 条）的平均 K 为 68.9，平均 token 为 42,554。

**对 fixed-K**（`results\SUMMARY_significance_v2.md`，n=119）

| vs | wr [95% CI] | W/L/T | 结论 | residual token / 基线 token | 节省 |
|---|---|---|---|---|---|
| fixed-10 | 0.853 [0.803, 0.899] | 88/4/27 | 优越 | 42,554 / 6,186 | −588% |
| fixed-100 | 0.437 [0.378, 0.496] | 20/35/64 | **未达非劣** | 42,554 / 61,791 | 31.1%（p=7.6e-16） |
| fixed-300 | 0.450 [0.387, 0.508] | 21/33/65 | **未达非劣** | 42,554 / 185,006 | 77.0%（p=2.9e-21） |
| matched-mean K=69 | 0.702 [0.643, 0.756] | 58/10/51 | **优越**（符号检验 p=2.4e-9） | 42,554 / 42,643 | ≈0 |

对 fixed-300 按 scope 分层：global 0.441、local 0.458，两层都未达非劣。对 matched-mean：local 0.675、global 0.729，两层都优越。

**对动态 K 基线**（`results\SUMMARY_baselines_significance.md`，n=119）

| vs | residual wr [95% CI] | W/L/T | 符号检验 p | 基线平均 K | 基线 token | Δtok（residual − 基线） |
|---|---|---|---|---:|---:|---|
| Taguchi | 0.954 [0.920, 0.983] | 110/2/7 | 2.44e-30 | 7.8 | 4,845 | +37,709 |
| TAA-k@top350 | 0.794 [0.735, 0.849] | 80/10/29 | 1.05e-14 | 35.1 | 21,670 | +20,884 |
| surprise@top350 | 0.580 [0.513, 0.647] | 44/25/50 | 0.0295 | 162.4 | 100,281 | −57,726（省 57.6%） |
| Self-Route | 0.550 [0.483, 0.613] | 39/27/53 | 0.175（**不显著**） | 214.7 | 132,365 | −89,811（省 67.9%，未计路由 token） |

**k\* 消融**：k*=3 对 k*=1 wr 0.672 [0.609, 0.731]（56/15/48）；k*=3 对 k*=5 wr 0.697 [0.639, 0.752]（57/10/52）。K 均值：k1 73.78 / k3 69.10 / k5 65.97。

**K3 对 K0**：wr(K3)=0.697 [0.643, 0.756]，56/9/54，符号检验 p=2.1e-9；平均 K 为 K3 68.9 / K0 93.1，token 省 26.0%（p_boot=1e-4）。global：K3 68.3 对 K0 118.2，wr 0.686，token 省 42.2%；local：wr 0.708，token 基本相同。

**诊断包 autoq_full_filtered**（`results\podcast_autoq_full_filtered\SUMMARY.md`，n=120，只作诊断）：K3 平均 64.94（local 59.42 / global 70.47）。对 fixed-10 wr 0.783 [0.725, 0.838]；对 fixed-100 wr 0.421 [0.371, 0.475]；对 fixed-300 wr 0.467 [0.408, 0.529]（bootstrap B=2000）。换用更强调 local/global 区分的查询后，Podcast 对深预算 fixed-K 的劣势依然存在。

**混合流量**：对 fixed-300，π_local=0.2 时 wr 0.445，π_local=0.5 时 0.448，都未达非劣，token 节省约 77%。

**裁判抽检**：Podcast 抽 32 对，精确一致 56.2%，κ=0.345。

## 9. 产物路径

- 切块：`data\podcast\text_units.parquet`
- 嵌入：`benchmarkqed\embeddings\podcast_doc_emb.npy`、`podcast_{data_local,activity_local,data_global,activity_global}_q_emb.npy`、`podcast_calib.json`
- 查询：`benchmarkqed\podcast\queries\*.json`
- K 表（取 `corpus==podcast` 的行）：`k_budgets\per_query_k3.csv`、`per_query_k1.csv`、`per_query_k5.csv`、`per_query_taguchi.csv`、`per_query_taa_k_top350.csv`、`per_query_surprise_top350.csv`、`per_query_self_route.csv`；诊断用：`per_query_taa_k.csv`、`per_query_surprise.csv`
- 重排缓存：`bge_m3_cache.json`（键前缀 `podcast|`）
- 答案：`results\answers\{residual_k3_rr,fixed_10_rr,fixed_100_rr,fixed_300_rr,matched_mean_rr,residual_k0_rr,residual_k1_rr,residual_k5_rr}\podcast\`、`results\answers\baselines\{taguchi,taa_k_top350,surprise_top350,self_route}\podcast\`
- 裁判结果：`results\judgments\podcast__residual_k3_rr__vs__{fixed_10_rr,fixed_100_rr,fixed_300_rr,matched_mean_rr}__judge_v2.jsonl`、`results\judgments\baselines\podcast__residual_k3_rr__vs__*__judge_v2.jsonl`、`results\judgments\k_ablation\podcast__*`、`results\judgments\k0_vs_k3\podcast__*`
- SUMMARY：`results\SUMMARY_significance_v2.md`、`SUMMARY_matched_mean_v2.md`、`SUMMARY_mixture_v2.md`、`SUMMARY_baselines_aq_judge_v2.md`、`SUMMARY_baselines_significance.md`、`SUMMARY_k_ablation.md`、`SUMMARY_judge_spotcheck.md`、`results\k0_vs_k3\SUMMARY.md`；K 汇总见 `k_budgets\SUMMARY_*.md`
- 逐查询对比表：`results\baselines_significance_paired.csv`、`results\k0_vs_k3\per_query_k0_vs_k3.csv`
- 诊断包：`benchmarkqed\podcast\autoq_full_filtered\`、`autoq_full_raw\`、`autoq_pilot_raw\`、`autoq_pilot_filtered\`、`settings_autoq_full.yaml`、`settings_autoq_pilot.yaml`；结果在 `results\podcast_autoq_full_filtered\`（含独立的 `bge_m3_cache.json`、`k_budgets\`、`answers\`、`judgments\`、`SUMMARY.md`）
- 失败分析：`analysis\PODCAST_FAILURE_ANALYSIS.md`
- 旧 IR 表（不作主张；Podcast 覆盖 119/120 条）：`ir_baselines_20260925\`

## 10. 已知问题与注意事项

- K0 对 K3、k* 消融存在生成路径混杂：Podcast 的 K3 答案走 Gemini 直连（2026-09-22），K0/K1/K5 答案走 OpenRouter（同一模型、同一 prompt、T=0）。近预算对照（三语料合计 |K3−K0|≤5，n=20）中 wr(K3)=0.425，没有看到路径带来的优势，但样本小。
- 裁判 v2 prompt 开头写的是“company earnings-call transcripts / documents”，这段话在 Podcast 上也原样使用，写论文时需要披露或修正。
- 基线答案的生成路由混用了 OpenRouter 和 Gemini 直连（同一模型），见第 4 节。
- n=359 与 n=119：见第 3 节缺失的那 1 条查询。
- Podcast 上 residual 系统性欠预算（平均 K≈69），对 fixed-100/300 都未达非劣，但对 matched-mean K=69 显著优越，说明问题在于预算的整体尺度，而不是按查询分配的方式（见 `analysis\PODCAST_FAILURE_ANALYSIS.md`）。
- 诊断包的筛选使用了 K0，不能与主线包合并报告。
