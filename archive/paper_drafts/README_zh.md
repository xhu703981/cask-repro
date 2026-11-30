# 论文草稿说明（residual-k3）

本目录归档 **ungated residual-k3** 在下一轮答案生成实验之前的当前结果。完整英文正文与表格见同目录 [`DRAFT_residual_k3.md`](DRAFT_residual_k3.md)：方法为稠密 top-3 QR 残差后的 soft-support 自适应深度 \(K=\mathrm{clip}(\lceil K_3\rceil,1,300)\)，上下文为 bge-reranker-v2-m3 重排 dense top-350；评测语料 AP News / Podcast / ECT-QA，指标为 pairwise judge v2 下相对 fixed-10/100/300 与 matched-mean 的非劣胜率与 token 节省（含 local/global 分层与 \(\pi_{\mathrm{local}}\) 混合）。数字均抄自 `results/SUMMARY_*_v2.md`，请勿在未重跑脚本前改表。
