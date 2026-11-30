# CASK 论文大纲（ARR October 2026，long paper，正文 8 页）

**暂定标题：** *CASK: Estimating Per-Query Retrieval Depth from Common-Component-Adjusted Similarity Support*

**全文主线：** 主线是 reranker 流水线（GTE top-350 → BGE reranker → top-K），hybrid 实验只作为鲁棒性检验。数字一律取自 `result for paper/`，文献见 `RELATED_WORK_NOTES.md`。

---

## 0. Abstract（约 200 词）
依次写这几句：
1. 问题：固定的 K 要么对局部问题浪费上下文，要么对全局问题给得不够。
2. 方法：CASK 只用一次 dense 打分算出 query 的软支撑数，再用语料的公共成分（不同文档之间的平均余弦）校准温度。不需要训练、不需要标签、不需要额外调用 LLM。
3. 局部/全局区分：local 平均 K 76.0，global 155.9，AUC 0.817。
4. 回答质量：显著优于 Taguchi、TAA-k、Self-Route 和 Fixed-10；和 Surprise、Fixed-100、Fixed-300 没有测出差异，同时比 Surprise 少用 30.2% 的上下文 token，比 Fixed-300 少用 60.2%。
5. 鲁棒性：换两个 embedding 模型、换成 hybrid 检索，以及用第二个 LLM 做评判和标注，结论都成立。

## 1. Introduction（约 1 页）
- **第 1 段，动机：** RAG 系统不仅要决定检索什么，还要决定检索多少。举一个局部问题和一个全局问题的例子，例子取自 AutoQ 的问题。
- **第 2 段，现有方法的不足：**
  - 截断启发式（Adaptive-k、TAA-k、Surprise）只看排序列表局部的形状，而且只在事实型 QA 上验证过；
  - LLM 路由（Self-Route）需要额外调用 LLM，而且只能在少数几档之间选；
  - 需要训练的方法（Adaptive-RAG、DynamicRAG）要标注数据。
- **第 3 段，关键观察：** 不同语料的余弦分布不能直接比较。Podcast 不同文档之间的平均余弦是 0.621，AP News 只有 0.486，所以同一个温度放到不同语料上，得到的支撑数尺度会不一样。这正是嵌入各向异性，也就是公共成分，在起作用。
- **第 4 段，方法一句话：** CASK 用闭式的 T=√(b/(1−b)) 来校准。
- **贡献列表：**
  1. CASK 方法，并解释它为什么这样校准；
  2. 在 3 个语料、360 道题上的端到端评测，每一项都做了显著性检验；
  3. 检验 embedding 模型、检索流水线和评判/标注者更换后，结论是否依然成立；
  4. 流量混合分析，看 local 问题占比变化时结论还成不成立。
- **Figure 1（可选，放在右栏顶部）：** 同一个语料里一个 local 问题和一个 global 问题的相似度曲线，标出各自的 CASK K。

## 2. Related Work（约 0.75 页）
分四段，每段结尾说明 CASK 和这类工作的区别：
1. **排序截断与重排深度：** BiCut、Choppy、AttnCut、Meng 2024、Huo 2026，以及 Surprise、Adaptive-k、TAA-k。
2. **Adaptive/dynamic RAG：** Self-RAG、Adaptive-RAG、DRAGIN、Self-Route、DynamicRAG、DPS，以及 tool-depth（Repantis 2026）。
3. **分数分布与 QPP：** Clarity、WIG、NQC。CASK 可以看作把 QPP 的思路从预测检索质量改为预测预算。
4. **嵌入几何：** SIF、All-but-the-Top、Ethayarajh 的各向异性研究。CASK 用统计方式去掉公共成分，不对向量做后处理。
- GraphRAG 和 BenchmarkQED 里"局部 vs 全局"的问题类型划分放在第 4 节的 setup 里引用。

## 3. Method（约 1.25 页）
### 3.1 问题设定
给定 query q、语料 C（N 个 chunk）和一个排序器，要估计 K(q)，把排序后的前 K 个 chunk 作为上下文。估计器只能用 query 和语料的嵌入。

### 3.2 软支撑数（soft support）
- s_i = cos(q, d_i)，z_i = (max_j s_j − s_i) / σ(s)
- S_T(q) = Σ_i exp(−z_i / T)
- 解释：S 是和最相关 chunk 差不多相关的 chunk 的有效个数。z 用标准差归一化，所以不同 query 之间的尺度可以比较。

### 3.3 公共成分温度（核心贡献）
- 把每个 chunk 的嵌入看成"公共成分 + 文档特有成分"两部分。不同文档的 chunk 之间，余弦的期望约等于公共成分的平方范数 b。
- 公共成分和特有成分的幅度比是 √b : √(1−b)，所以取 T_C = √(b/(1−b))。公共成分越强，相似度之间的差距就越要放宽。
- b 的算法：对不同文档的 chunk 对精确求平均余弦，用"和向量"技巧算，复杂度 O(Nd)。整个语料只算一次，不需要标签。
- 三个语料的 T 值：AP News 0.972，Podcast 1.280，ECT 1.023。

### 3.4 规模归一化与执行
- K_est = max(1, ⌈S · N_ref / N⌉)。
- **⚠️ 待决定：N_ref = 3037 怎么解释。** 建议写成"支撑数占语料的比例 × 一个参考语料规模"。N_ref 在同一语料内对所有 query 相同，所以不影响语料内的排序，只决定全局尺度；要说明它就是 AP News 的 chunk 数，而且没有调过。
- 执行时 K_eval = min(K_est, 350)，因为共享候选池只有 350 个。估计器本身没有上限。

### 3.5 复杂度
一次矩阵向量乘法，O(Nd)，和 dense 检索本身同一量级。

- **Algorithm 1**：五行伪代码。

## 4. Experimental Setup（约 1.25 页）
- **语料：** Table 1 放语料统计，数据来自 `00_key_tables/gte_corpus_calibration.csv`：chunk 数、文档数、b、T。
  - AP News 和 Podcast 来自 BenchmarkQED / GraphRAG，600 token 切块，重叠 100；
  - ECT 来自 ECT-QA 的转写，600 token 切块，不重叠。
- **问题：** AutoQ 四类问题，每类每个语料 30 道，共 360 道。ECT 的问题是我们用 AutoQ 自己生成的（gpt-4o-mini）。
- **流水线：** gte-large-en-v1.5 全语料检索 top-350 → bge-reranker-v2-m3 重排 → 取前 K 个 → gemini-2.5-flash 生成答案，temperature 0，所有方法用同一个 prompt。
- **Baseline：** 7 个，每个方法用一句话说明实现方式和改动，完整细节放附录 A。
- **评测：**
  1. 回答质量：成对比较，正反两个方向各判一次，四项标准，平局记 0.5；
  2. token 成本：所选 chunk 的 token 数之和；
  3. 检索 F1：用每道题 top-500 的 LLM 相关性标签，≥2 算相关。
- **统计方法：** bootstrap 95% CI；在 7 个 baseline 上做 Holm 校正；token 用配对 Wilcoxon 检验；明确说明"不显著"不等于等价。

## 5. Results（约 2.5 页）
### 5.1 CASK 能否区分局部和全局问题（约 0.4 页）
- 数据：`00_key_tables/scope_separation.csv`。各语料 AUC 分别为 0.824、0.692、0.935；分层检验 p = 5e-5。
- **Figure 2：** 每个语料 local 和 global 问题的 K 分布，用箱线图或小提琴图。
- 顺带说明：K 和 oracle K 的 Spearman 相关是 0.69（rerank 后），但平均绝对误差约 75，也就是排序准、绝对尺度偏差大。

### 5.2 回答质量与成本（主结果，约 0.9 页）
- **Table 2（全文最重要的表）：** 7 个 baseline，每行列出胜率 [CI]、Holm p、两边的 token 数、节省比例、token 检验的 Holm p。数据来自 KEY_RESULTS 第 5 节。
- **Figure 3：** 质量—成本散点图，x 轴是平均上下文 token，y 轴是 CASK 胜率。
- 要讲清三件事：
  1. 对 Self-Route，CASK 更好也更省；
  2. 对 Surprise 和 Fixed-300，没测出质量差异，但分别省 30.2% 和 60.2%；
  3. CASK 比 Fixed-100 多用 16.1% 的 token，质量上也没测出差异。**这一点必须如实写**：在 1:1 的 local/global 配比下，Fixed-100 是一个很有竞争力的对手，引出 5.4。

### 5.3 检索截断质量（约 0.4 页）
- 数据：KEY_RESULTS 第 4 节。F1 对 7 个 baseline 都显著提升。
- 可以另做一张小表，或者和 Table 2 合并。

### 5.4 流量混合（约 0.3 页）
- 数据：`05_traffic_mixture/`。重点讲两件事：
  - local 占比到 80% 时，CASK 对 Fixed-100 从多用 token 变成少用 7.1%；
  - 对 Fixed-300 的节省从 52% 增加到 68%。

### 5.5 更换 embedding 模型（约 0.4 页）
- **Table 3：** 4 个模型分别列出平均 K、local K、global K、AUC，以及和 GTE 的 Spearman 相关，数据来自 `01_embedding_robustness/`。
- 讲清 Qwen3 这个负面结果：局部/全局的排序保住了（AUC 0.782），但只给 query 加 instruction 的不对称编码让 K 缩小了大约 5 倍。

## 6. Robustness（约 0.6 页）
### 6.1 hybrid 检索、不用 reranker
- 数据：`08_hybrid_no_reranker/`。一段文字加一张小表或一行摘要。
- 讲三件事：
  - 权重是在 60 题上选的，在另外 300 题上验证；
  - 对 Self-Route 依然更好且更省；
  - 对 Surprise 的劣势不显著。Fixed-300 在这里显著更好，但要用 2.55 倍的上下文，这是去掉 reranker 后暴露出的质量和成本边界。
### 6.2 更换评判者和标注者
- 数据：`09_*` 和 `10_*`，写两三句话，细节放附录。
- 评判者：三个裁判几乎从不判出相反的胜负；主裁判给的胜率落在两个 GPT 之间，和多数投票的结果接近。
- 标注者：二值 κ 0.684；换成 gpt-4.1 的标签后，7 个 F1 差值方向全部不变。

## 7. Conclusion（约 0.2 页）

## Limitations（ARR 要求必须有，不计入页数）
1. 评判和相关性标签都来自 LLM，没有人工标注；已经用第二个模型做了一致性检验，但仍是局限。
2. Qwen3 说明 CASK 对编码是否对称很敏感。
3. Podcast 上区分度较弱，可能和它文档少、每篇很长有关。
4. 这些实验只能说明没测出差异，不能证明等价，因为没有做非劣效检验。
5. N_ref 只决定全局尺度；K 的绝对值偏差较大（和 oracle K 的平均绝对误差约 75）。
6. 只测了英文、三个领域，以及一个生成模型。

## Ethics / Responsible NLP checklist
写明数据许可：BenchmarkQED 的数据按其仓库的许可发布，ECT-QA 是 MIT 许可；说明 API 花费；不涉及个人信息。

## 附录
- **A.** 每个 baseline 的实现细节，以及候选池不对称的说明
- **B.** top-350 修正的审计
- **C.** hybrid 权重选择
- **D.** 裁判一致性的完整表格（三个裁判）
- **E.** 标注一致性和 F1 复算
- **F.** 按语料和问题类型拆开的细表
- **G.** 所有 prompt：生成、评判、标注、Self-Route 路由

---

## 待你决定或确认
1. **Podcast 语料的版本：** 我们的是 60 篇文档、1,829 个 chunk；BenchmarkQED 目前的版本是 70 集，GraphRAG 原文是 1,669 个 chunk。具体用的是哪一个？
2. **N_ref 的写法**，按 3.4 的建议写行不行？
3. 作者信息和 ARR 需要的元数据（投稿时是匿名的）。
