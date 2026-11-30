# Related work 核查笔记（2026-09-30）

每篇论文的出处都对照 arXiv、ACL Anthology、ACM DL 或出版方页面核对过，对应的 bib key 都在 `references.bib` 里。每一条写三件事：它做什么、和 CASK 的关系、论文里怎么引用。

---

## A. 数据与评测框架

### GraphRAG — `edge2024graphrag`
- Edge et al., arXiv:2404.16130（v1 2024-04，v2 2025-02）。
- 提出"局部问题 vs 全局 sensemaking 问题"的区分：像"数据集里的主要主题有哪些"这类全局问题，本质是面向查询的摘要（query-focused summarization），常规 RAG 处理不好。
- 评测用 LLM 对两个答案做 head-to-head 比较，标准是 comprehensiveness、diversity、empowerment，directness 作为对照标准。每对答案重复判 5 次。
- 原文的数据：Podcast 是 *Behind the Tech with Kevin Scott* 的转写，1,669 个 600 token 的 chunk，重叠 100（约 1M token）；News 是 3,197 个 chunk（约 1.7M token）。
- **和 CASK 的关系：** 我们的动机（局部/全局问题需要的上下文量不同）和评测标准都来自这篇。

### BenchmarkQED / AutoQ / AutoE — `edge2025benchmarkqed`
- 微软研究院博客（2025-06-05，作者 Edge, Trinh, Morales Esquivel, Larson）加 GitHub `microsoft/benchmark-qed`。目前没有正式论文，只能引博客和代码。
- **AutoQ** 按两个维度生成四类问题：
  - 来源：data 由数据集摘要驱动，activity 由 persona 和任务驱动
  - 范围：local 只需要少数文本区域，global 需要跨大部分语料推理
  - 组合起来就是 data-local、activity-local、data-global、activity-global。
- **AutoE** 用 LLM-as-judge 做成对比较，标准是 relevance、comprehensiveness、diversity、empowerment，和我们裁判 prompt 的四项标准一致。
- 数据集：AP News 是 1,397 篇美联社健康类新闻，和我们的 1,397 篇文档完全吻合；Podcast 在 BenchmarkQED 里是更新版，**有 70 集**。
- ⚠️ **待确认：** 我们的 Podcast 语料是 60 篇文档、1,829 个 chunk，既不是 BenchmarkQED 的 70 集，也不是 GraphRAG 原文的 1,669 个 chunk。需要确认具体用的是哪个版本。

### ECT-QA — `han2025tgrag`
- Han et al., "RAG Meets Temporal Graphs"，arXiv:2510.13590，MIT 许可，数据在 HF `austinmyc/ECT-QA`。
- 内容是 24 家上市公司 2020–2024 年的 480 份财报电话会议转写，原数据集自带 1,105 个具体问题和 100 个抽象问题。
- **我们的用法：** 只用了转写文本，按 600 token、不重叠切块，得到 3,148 个 chunk；没有用原生问题，而是用 AutoQ 重新生成了四类问题。论文里要写明这是我们自己补的第三个语料，以及切块方式和另外两个语料不同。

---

## B. Baseline（按实现逐一核对过）

### Adaptive-k（Taguchi）— `taguchi2025adaptivek`
- Taguchi, Maekawa, Bhutani，EMNLP 2025 Main，arXiv:2506.08479，代码在 megagonlabs/adaptive-k-retrieval。
- 方法：把 query 和候选文档的余弦相似度降序排列，只在前 90% 里找相邻差值最大的位置，截在那里，再多取 B=5 个作缓冲。单次完成，不调参，不需要额外的 LLM 调用。
- 原文针对的是长上下文 QA：HELMET 里的 HotpotQA/NQ/TriviaQA，以及聚合型 QA 的 HoloBench。对比了 Self-Route 和 Self-RAG。
- **我们的实现：** 在全语料 GTE 余弦分数上做同样的最大间隙规则，`ignore_extreme_tail=0.1`，`retrieve_more=5`。平均 K 约 13。
- **局限：** 最大间隙在全语料的分数分布上常常出现在最前面，所以 K 很小，碰到全局问题就明显不够。

### TAA-k — `song2026taak`
- Song et al.（37 Interactive Entertainment AI Lab 和武汉大学），arXiv:2606.11907，2026-06；Springer 上已有章节版本。代码在 github.com/37-ailab/TAA-k，MIT 许可。
- 方法：
  1. 在归一化的排序相似度曲线上用 Kneedle 找拐点；
  2. 在拐点附近一个宽度约为 √(N log N) 的窗口里，对每个候选 k 用 GPD 拟合尾部超出量，计算 Cramér–von Mises 统计量；
  3. 取统计量最小的 k。
- 原文数据集是 WebQuestions、2WikiMultiHopQA、MuSiQue，对比了 Adaptive-k、Self-Route、Surprise 和 Oracle。
- **我们的实现：** 直接调用上游代码。全语料版本在 360 道题上全部饱和到 K=300，因此改用 dense top-350 作为候选池。这个不对称要在论文里如实披露。

### Surprise — `bahri2023surprise`
- Bahri, Zheng, Tay, Metzler, Tomkins，SIGIR 2023（DOI 10.1145/3539618.3592066），arXiv 版本 2010.09797（2020 年挂出）。
- 方法：用极值理论把排序分数的尾部拟合成 Generalized Pareto 分布，把每个分数换算成 surprise 值 −log(1−F)，一直保留到 surprise 值低于 −log p 为止。
- **我们的实现：** 用 TAA-k 仓库里的 `TrueSurpriseTruncation`，参数全用默认值（p=0.1，两端各修剪 0.05）。全语料版本同样全部饱和到 300，所以也用 top-350 候选池。
- 在所有 baseline 里它最强，平均 K 约 167。

### Self-Route — `li2024selfroute`
- Li, Li, Zhang, Mei, Bendersky，EMNLP 2024 Industry Track，881–893 页。
- 原方法：先让 LLM 用检索到的 chunk 试着回答；如果它回答"unanswerable"，就把问题交给能读全文的长上下文 LLM。
- **我们的改动：** 语料太大，没有"读全文"这一档，所以改成两档，K∈{10, 300}。用 rerank 后的 top-10 作种子，gemini-2.5-flash 判断能不能答，判"不能答"就升到 300。路由调用每题约 6k token，单独计入成本。

---

## C. 截断深度与排序截断（ranked list truncation, RLT）

这一类工作和我们要解决的"K 取多少"最接近，但都是在排好序的列表上学一个截断点。

| Key | 论文 | 要点 |
|---|---|---|
| `lien2019bicut` | Lien, Cohen, Croft, ICTIR 2019，"An Assumption-Free Approach to the Dynamic Truncation of Ranked Lists"（BiCut） | 用 Bi-LSTM 在每个位置判断"继续"还是"结束" |
| `bahri2020choppy` | Bahri et al., SIGIR 2020，Choppy | 用 Transformer 直接优化 IR 指标 |
| `wu2021attncut` | Wu et al., AAAI 2021，4453–4461 页，AttnCut | 全局注意力，用 RAML 直接优化 F1 |
| `meng2024rlt` | Meng et al., SIGIR 2024，141–151 页 | 在 LLM 重排场景下重新评估 RLT，截断的目的是给重排器省成本 |
| `huo2026rerankdepth` | Huo, Parry, Clarke, Ganguly, SIGIR 2026，"Optimal Re-Ranking Depth" | 用 LLM 相关性标签定出每个 query 的最优重排深度，发现这个深度随 query 差异很大 |

**CASK 的区别：**
- 这些方法大多需要**监督训练**（BiCut、Choppy、AttnCut），或者只看**排序列表局部的形状**（间隙、拐点、尾部）；
- CASK 不需要训练，用的是**整个语料的相似度分布**，并且用一个语料层面的统计量做校准；
- 它们大多在 web 检索或事实型 QA 上评测，CASK 是在全局 sensemaking 场景下评测的。

---

## D. Adaptive / dynamic RAG（决定"要不要检索、检索多少、检索几轮"）

| Key | 论文 | 做法 | 相对 CASK 的代价 |
|---|---|---|---|
| `asai2024selfrag` | Self-RAG, ICLR 2024 | 训练 LM 输出 reflection token，按需检索并自我评判 | 需要微调 |
| `jeong2024adaptiverag` | Adaptive-RAG, NAACL 2024 | 用 T5 分类器预测问题复杂度，在不检索、单步、多步之间路由 | 需要标注和训练 |
| `su2024dragin` | DRAGIN, ACL 2024 | 生成过程中按 token 的不确定性决定何时检索 | 多轮生成 |
| `sun2025dynamicrag` | DynamicRAG, NeurIPS 2025 | 把重排器当作 RL agent，同时调整文档顺序和数量 | 7B/8B 模型，需要 RL 训练 |
| `meng2025dps` | DPS, arXiv:2508.09497 | 监督训练的段落选择器，建模段落之间的依赖 | 需要训练 |
| `repantis2026tools` | arXiv:2605.24660 | 为 LLM agent 决定展示多少个工具，提出 chance-corrected 指标 BoR，并用 RL 学每个 query 的列表深度 | 对象是工具，不是段落，但问题结构相同 |
| `zhang2026eahr` | arXiv:2608.07152 | 精确的自适应 hybrid 检索，避免固定 Top-L 截断带来的融合误差 | 关注检索执行深度，不是生成用的上下文预算，可以作为 hybrid 设置的背景 |

另外可以引用 `liu2024lost`（Lost in the Middle, TACL 2024），用来说明上下文越长不一定越好。

**定位：** CASK 属于"单次、不训练、不额外调用 LLM"的这一档，和 Adaptive-k、TAA-k、Surprise 同类；但它用语料层面的校准，专门处理局部/全局问题跨度大的情况。

---

## E. Query performance prediction（QPP）：用分数分布做信号

这一类工作是 CASK 最直接的思想来源之一，**审稿人很可能会问**，一定要引。

| Key | 论文 | 做法 |
|---|---|---|
| `cronen2002clarity` | Clarity, SIGIR 2002 | 比较检索结果的语言模型和整个语料的语言模型 |
| `zhou2007wig` | WIG, SIGIR 2007 | 看 top 文档的分数比语料整体高出多少 |
| `shtok2012nqc` | NQC, TOIS 2012 | 用 top 文档分数的标准差，再除以语料层面的分数做归一化 |

**和 CASK 的相似点：** QPP 也是只用检索分数的分布，并且拿语料层面的量做参照。WIG 和 NQC 都用语料分数归一化，这和我们"去掉公共成分"的做法思路相近。

**不同点：** QPP 预测的是检索效果好不好，CASK 预测的是需要多少证据，也就是预算。可以写成："CASK 可以看作把 score-distribution QPP 的想法，从预测质量改为预测预算。"

---

## F. 嵌入几何与"公共成分"

CASK 名字里的 *common component* 就对应这条线，需要用它来解释为什么要去掉语料的公共相似度。

| Key | 论文 | 要点 |
|---|---|---|
| `arora2017sif` | SIF, ICLR 2017 | 句向量减去第一主成分，也就是"common component removal"，这个术语出自这里 |
| `mu2018allbutthetop` | All-but-the-Top, ICLR 2018 | 词向量减去均值方向和前几个主方向；这些方向对所有词都共享，编码的是频率而不是语义 |
| `ethayarajh2019contextual` | Ethayarajh, EMNLP 2019，55–65 页 | 上下文表示是各向异性的锥形分布，任意两个向量之间都有一个基线余弦 |

**CASK 的做法：** 我们不对向量做后处理，而是**用统计的方式**去掉公共成分。具体是用"不同文档 chunk 之间的平均余弦"b 来估计语料的背景相似度，然后令温度 T=√(b/(1−b))。直观理解：b 越高，所有 chunk 共享的方向越强，相似度之间的差距就越要按这个背景来缩放。Podcast 的 b 是 0.621，AP 是 0.486，这就解释了为什么不能对所有语料用同一个温度。

---

## G. 模型

| Key | 用途 |
|---|---|
| `zhang2024mgte` | gte-large-en-v1.5（主实验）和 gte-multilingual-base（鲁棒性实验），EMNLP 2024 Industry |
| `chen2024m3` | BGE-M3（鲁棒性实验）；bge-reranker-v2-m3 基于同一个 backbone，Findings ACL 2024，2318–2335 页 |
| `zhang2025qwen3emb` | Qwen3-Embedding-0.6B（负面的校准结果）。它只给 query 加 instruction，文档不加，这种编码上的不对称是它 K 尺度偏小的原因 |
| `comanici2025gemini25` | 生成、评判和标注用的 gemini-2.5-flash |
| `cormack2009rrf` | RRF（k=60），hybrid 实验用 |
| `robertson2009bm25` | BM25，hybrid 实验用 |
| `satopaa2011kneedle` | Kneedle 拐点检测，描述 TAA-k 时用 |

---

## H. 评判与标注的可靠性

| Key | 用途 |
|---|---|
| `zheng2023judge` | LLM-as-judge 的标准引用，同时指出位置偏差，这是我们正反两个方向都判一次的理由 |
| `thomas2024llmrel` | LLM 相关性标注可以接近人工标注，SIGIR 2024，1930–1940 页 |
| `upadhyay2024umbrela` | UMBRELA，开源复现 Bing 的 LLM 相关性标注器 |
| `clarke2024llmrelcant` | 反方观点：LLM 标注还不能替代人工。写 Limitations 时引用 |

---

## I. 统计

`holm1979`（Holm 校正）、`efron1979bootstrap`（bootstrap）、`cohen1960kappa`（Cohen's κ）、`fleiss1971kappa`（Fleiss' κ）。

---

## 审稿人可能追问、需要在正文说清楚的点

1. **为什么 TAA-k 和 Surprise 用 top-350 候选池，而 CASK 用全语料？** 因为这两个方法在全语料上全部饱和到 K=300，没有区分度。这个不对称要写进正文或附录。
2. **为什么 Self-Route 被改成两档？** 语料有 1–1.8M token，没法整份读入，"读全文"这一档不可行。
3. **为什么不和 Self-RAG、Adaptive-RAG、DynamicRAG、DPS 比？** 它们都需要训练或微调模型。CASK 定位是不训练、单次完成的预算估计器，所以只和同类方法比。
4. **和 QPP 的关系**，见 E 节。
