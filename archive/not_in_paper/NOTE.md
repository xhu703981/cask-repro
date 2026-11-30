# Not in the paper

`17_nfcorpus/` is the NFCorpus run. `paper_cask/main_revised.tex` does not report it. The script remains at `archive/legacy_scripts/nfcorpus_ir.py`.

AB-RAG, DynamicRAG, and the question-only LLM budget are not among the seven baselines in lines 187-194 and appendix `app:baselines`. Their runners stay in `archive/legacy_scripts/` (`compute_ab_rag_k.py`, `compute_dynamicrag_k.py`, `llm_k_baseline.py`). `compute_dynamicrag_k.py` says it is a budget-only stub and does not load weights. The question-only numbers that the robustness section does state stay in `results/paper/13_llm_k_baseline/`.
