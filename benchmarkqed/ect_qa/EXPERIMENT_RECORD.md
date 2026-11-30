# 实验记录：ECT-QA（residual-k3 主线）

> 编写日期：2026-09-27（America/New_York）。内容依据工作区中的脚本、配置、SUMMARY 和 docs 整理，未做重算。路径都相对于 `C:\Users\xhu70\Documents\adaptive-k\residual_k3_workspace\`。
> 共享协议见 `docs\EXPERIMENT_PROTOCOL_mainline.md`。

## 1. 语料来源与切块

- 来源：ECT-QA（“RAG Meets Temporal Graphs”，arXiv 2510.13590，MIT 许可），包含 24 家上市公司 2020–2024 年共 480 份财报电话会议转写（`data\_raw\ect_qa\README.md`；原始文件在仓库根目录 `data\_raw\ect_qa\`）。
- 切块：仓库根目录 `scripts\ingest_mhrag_ect.py` 中的 `ingest_ect()`。每份转写前加 `Company / Sector / Period / Split(new|old) / URL` 头，正文取 `cleaned_content`（缺失时用 `raw_content`），然后用 tiktoken `cl100k_base` 切成 **600 token 窗口，不重叠**；不足 100 token 的尾块并入前一块（合并后不超过 600），否则丢弃。
- 结果：`data\ect_qa\text_units.parquet`，3,148 个 chunk，480 篇文档，token 总数 1,782,860，每块 `n_tokens` 中位数 600、最小 102、最大 600。
- 与 AP/Podcast 的差别：AP/Podcast 使用 600/100 重叠切块，ECT 不重叠。写论文时需要说明这一点。

## 2. 嵌入

- 模型：`BAAI/bge-large-en-v1.5`（1024 维，归一化；查询加前缀 `"Represent this question for searching relevant passages: "`，文档不加）。
- 文件：`benchmarkqed\embeddings\ect_qa_doc_emb.npy`，形状 (3148, 1024)；查询嵌入为 `benchmarkqed\embeddings\ect_qa_{qtype}_q_emb.npy`。（嵌入由 `scripts\embed_new_corpora.py`、`scripts\embed_new_queries.py` 生成，位于仓库根目录）

## 3. 查询集

- 由 benchmark_qed AutoQ 在 `benchmarkqed\ect_qa\input\text_units.csv`（由仓库根目录 `scripts\prep_autoq_new_corpora.py` 导出）上重新生成，配置为 `benchmarkqed\ect_qa\settings_autoq.yaml`：生成模型 `gpt-4o-mini`，聚类嵌入 `text-embedding-3-small`，AutoQ 内部按 `o200k_base` 600/100 切块，20 个簇 × 每簇 10 个样本，seed 42；四类各 30 条，oversample 2.0；activity 类为 3 个 persona × 3 个任务 × 5 个实体。AutoQ 原始输出在 `benchmarkqed\ect_qa\autoq_output\`。
- 最终查询包：`benchmarkqed\ect_qa\queries\*.json`，共 120 条（local 60 / global 60）；AQ 比较 n=120。
- ECT-QA 原生问题（`data\ect_qa\native_questions.json`）没有使用。

## 4. 答案生成流程与 API 路径

- 流程：全语料 dense（bge-large）top-350 → `BAAI/bge-reranker-v2-m3` 重排（`bge_m3_cache.json`，本语料键数：42,000（120 条查询 × 350））→ top-K 作为上下文。
- 生成：gemini-2.5-flash，temperature=0，max_tokens=8192，prompt 为 `"Based on the following context, answer the question. Be comprehensive and specific.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"`（所有方法相同）。
- token 口径：`context_tokens` 等于所选 chunk 的 `n_tokens` 之和。

| 产物 | 生成 API | 裁判 API |
|---|---|---|
| `residual_k3_rr` 和 `fixed_10/100/300_rr` | OpenRouter `google/gemini-2.5-flash`（`scripts\run_aq_ect_residual_vs_fixed.py`，同时补齐 ECT 的 bge 缓存） | 对 fixed 的裁判 v2 走 OpenRouter（`scripts\run_aq_ect_residual_k3_judge_v2.py`） |
| `matched_mean_rr`（K=141） | OpenRouter（`scripts\run_aq_matched_budget.py`） | OpenRouter |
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
| Taguchi Adaptive-k（arXiv 2506.08479） | 在每条查询的长上下文候选池上按最大相邻分数差截断，再多取 retrieve_more 个 | 最大间隙规则，`ignore_extreme=0.0`、`ignore_extreme_tail=0.1`、`retrieve_more=5` | 候选池改为**全语料** dense 分数，与 residual 的 K 选择池一致 | 平均 8.17，中位数 7（local 8.82 / global 7.52） |
| TAA-k（arXiv 2606.11907） | Kneedle 找拐点，再在窗口内做 GPD + Cramér–von Mises 截断 | 直接调用上游 `_knee_detection` 和 `evtCvmWindowTruncation`，默认参数 | K 选择池改为 **dense top-350**，因为全语料池 360/360 条都饱和在 K=300 | top-350：平均 28.23，中位数 25，触顶 2 条；全语料版 120/120 条为 300 |
| Surprise / TrueSurpriseTruncation（Bahri, arXiv 2010.09797） | 对分数尾部拟合 GPD，按 surprise 值是否超过 −log p 截断 | 上游默认 p=0.1、修剪 0.05/0.05、MIN_NOISE_RATIO=0.30、MIN_EXCESS_COUNT=5 | K 选择池改为 **dense top-350**，因为全语料池 360/360 条饱和在 300 | top-350：平均 177.43，中位数 193，没有触顶；全语料版全为 300 |
| Self-Route（arXiv 2407.16833） | 用检索 chunk 试答，“unanswerable” 则升级到长上下文 LLM 读全文 | 先试答再升级的路由规则（关键词 `unanswerable`） | 没有“全文”一档，改为两档 K∈{10,300}；路由调用约 6.4k token/查询，单独记在 `docs\COST_ACCOUNTING.md`，不计入主表 context_tokens | 升级率 0.700，平均 213.0（36 条为 10，84 条为 300；global 升级率 0.900） |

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

**K3 预算**：平均 140.78，中位数 131，触顶率 4.2%；local 110.45 / global 171.12（local/global 分层清楚）。K0 平均 114.21（local 59.72 / global 168.71）。AQ 集的平均 token 为 82,972。

**对 fixed-K**（`results\SUMMARY_significance_v2.md`、`SUMMARY_ect_residual_k3_v2.md`，n=120）

| vs | wr [95% CI] | W/L/T | 结论 | residual token / 基线 token | 节省 |
|---|---|---|---|---|---|
| fixed-10 | 0.783 [0.725, 0.838] | 77/9/34 | 优越 | 82,972 / 5,920 | −1302% |
| fixed-100 | 0.525 [0.463, 0.588] | 32/26/62 | 非劣 | 82,972 / 58,995 | −40.6%（residual 更贵） |
| fixed-300 | 0.546 [0.483, 0.613] | 38/27/55 | **非劣** | 82,972 / 175,756 | **52.8%**（p=1.3e-20） |
| matched-mean K=141 | 0.542 [0.479, 0.604] | 34/24/62 | 非劣 | 82,972 / 82,778 | ≈0 |

按 scope 分层对 fixed-300：global 0.508 [0.417, 0.600]，**未达非劣**；local 0.583 [0.483, 0.675]，非劣。

**对动态 K 基线**（`results\SUMMARY_baselines_significance.md`，n=120）

| vs | residual wr [95% CI] | W/L/T | 符号检验 p | 基线平均 K | 基线 token | Δtok（residual − 基线） |
|---|---|---|---|---:|---:|---|
| Taguchi | 0.850 [0.796, 0.900] | 91/7/22 | 9.44e-20 | 8.2 | 4,841 | +78,131 |
| TAA-k@top350 | 0.675 [0.617, 0.733] | 52/10/58 | 5.71e-08 | 28.2 | 16,728 | +66,244 |
| surprise@top350 | 0.588 [0.512, 0.658] | 49/28/43 | 0.0220 | 177.4 | 104,014 | −21,043（省 20.2%） |
| Self-Route | 0.613 [0.542, 0.683] | 54/27/39 | 0.0036 | 213.0 | 125,248 | −42,277（省 33.8%，未计路由 token） |

按 scope 分层：对 surprise，local 为 0.508（不显著）、global 为 0.667；对 Self-Route，local 为 0.558（不显著）、global 为 0.667。

**k\* 消融**：k*=3 对 k*=1 wr 0.583 [0.525, 0.642]（37/17/66；k3 多用 9,993 token，p=1.3e-4）；k*=3 对 k*=5 wr 0.546 [0.483, 0.608]（36/25/59，不显著）。K 均值：k1 123.68 / k3 140.78 / k5 141.54。

**K3 对 K0**：wr(K3)=0.550 [0.483, 0.613]，38/26/56，p_boot=0.129（**不显著**）；平均 K 为 K3 140.8 / K0 113.3，token 多 24.0%。local：K3 110.5 对 K0 60.3，wr 0.658（显著），token 多 82.6%；global：wr 0.442（不显著）。

**混合流量**：对 fixed-300，π_local ∈ {0.2, 0.5, 0.8} 时 wr 分别为 0.524 / 0.546 / 0.568，都达到非劣但未达优越，token 节省 47%–59%。

**裁判抽检**：ECT 抽 32 对，精确一致 71.9%，κ=0.566（三个语料中最高）。

**v1 裁判（已取代）**：`results\SUMMARY_ect.md` 用的是 Prefer-TIE 的 v1 裁判，结果几乎全为 TIE（例如对 fixed-100 为 119/120 TIE），已被 v2 取代，不作为结果使用。

## 9. 产物路径

- 切块：`data\ect_qa\text_units.parquet`
- 嵌入：`benchmarkqed\embeddings\ect_qa_doc_emb.npy`、`ect_qa_{data_local,activity_local,data_global,activity_global}_q_emb.npy`、`ect_qa_calib.json`
- 查询：`benchmarkqed\ect_qa\queries\*.json`
- K 表（取 `corpus==ect_qa` 的行）：`k_budgets\per_query_k3.csv`、`per_query_k1.csv`、`per_query_k5.csv`、`per_query_taguchi.csv`、`per_query_taa_k_top350.csv`、`per_query_surprise_top350.csv`、`per_query_self_route.csv`；诊断用：`per_query_taa_k.csv`、`per_query_surprise.csv`
- 重排缓存：`bge_m3_cache.json`（键前缀 `ect_qa|`）
- 答案：`results\answers\{residual_k3_rr,fixed_10_rr,fixed_100_rr,fixed_300_rr,matched_mean_rr,residual_k0_rr,residual_k1_rr,residual_k5_rr}\ect_qa\`、`results\answers\baselines\{taguchi,taa_k_top350,surprise_top350,self_route}\ect_qa\`
- 裁判结果：`results\judgments\ect_qa__residual_k3_rr__vs__{fixed_10_rr,fixed_100_rr,fixed_300_rr,matched_mean_rr}__judge_v2.jsonl`、`results\judgments\baselines\ect_qa__residual_k3_rr__vs__*__judge_v2.jsonl`、`results\judgments\k_ablation\ect_qa__*`、`results\judgments\k0_vs_k3\ect_qa__*`
- SUMMARY：`results\SUMMARY_significance_v2.md`、`SUMMARY_matched_mean_v2.md`、`SUMMARY_mixture_v2.md`、`SUMMARY_baselines_aq_judge_v2.md`、`SUMMARY_baselines_significance.md`、`SUMMARY_k_ablation.md`、`SUMMARY_judge_spotcheck.md`、`results\k0_vs_k3\SUMMARY.md`；K 汇总见 `k_budgets\SUMMARY_*.md`
- 逐查询对比表：`results\baselines_significance_paired.csv`、`results\k0_vs_k3\per_query_k0_vs_k3.csv`
- 原始数据和切块脚本（仓库根目录）：`data\_raw\ect_qa\`、`scripts\ingest_mhrag_ect.py`（该脚本同时含 MultiHop 的 ingest 函数，属于共享脚本，已保留）、`scripts\prep_autoq_new_corpora.py`、`scripts\embed_new_corpora.py`、`scripts\embed_new_queries.py`
- AutoQ：`benchmarkqed\ect_qa\settings_autoq.yaml`、`input\`、`autoq_output\`
- ECT 的 fixed 对比专用文件：`results\roster_ect_residual_k3_v2.csv`、`budget_tokens_ect_residual_k3_v2.csv`、`judgments_flat_ect_residual_k3_v2.csv`、`SUMMARY_ect_residual_k3_v2.md`

## 10. 已知问题与注意事项

- K0 对 K3、k* 消融存在生成路径混杂：ECT 的 K3 答案和 K0/K1/K5 答案都走 OpenRouter，**不受**这一混杂影响；这一问题只存在于 AP/Podcast。
- 裁判 v2 prompt 开头写的是“company earnings-call transcripts / documents”，这段话本来就是为 ECT 写的，在 ECT 上没有问题。
- 基线答案的生成路由混用了 OpenRouter 和 Gemini 直连（同一模型），见第 4 节。
- ECT 的切块不重叠（600/0），与 AP/Podcast 的 600/100 不同。
- ECT 对 fixed-300 的非劣只在整体层面成立，global 层未达非劣，需要分层报告。
- 在 ECT 上 K3 比 K0 多用 24% token，而质量提升不显著（p=0.129），残差修正在 ECT 上的价值有限。
