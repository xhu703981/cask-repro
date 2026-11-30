# Paper result map

The full chain is `python -m cask pipeline --config configs/primary_pipeline.yaml`. `--dry-run` resolves every stage. A real run writes under `results/runs/primary` and, because `overwrite_shipped` is false, leaves `results/paper/` as shipped. The historical commands below are the scripts that produced those shipped files. `src/cask` does not import them.

The seven baselines in the pipeline are Adaptive-k, TAA-k, Surprise, Self-Route, and Fixed-10/100/300 (`paper_cask/main_revised.tex` lines 187-194 and appendix `app:baselines`).

Regenerate the map with `python -m cask plan --dry-run`. That command also prints whether each input file is in the clone.

| Id | Shipped directory | Manuscript | Command | API if the historical script is run |
|---|---|---|---|---|
| `00_paper_formula` | `results/paper/00_key_tables` | Eq. `eq:khat`, lines 138 and 185 | `python -m cask estimate --config configs/experiments/00_paper_formula.yaml --output results/runs/00_paper_formula.csv` | no |
| `00_published_budgets` | `results/paper/00_key_tables` | Shipped budget file checked by the old ablation script. The manuscript formula is `00_paper_formula`. | `python -m cask estimate --config configs/experiments/00_published_budgets.yaml --output results/runs/00_published_budgets.csv` | no |
| `01_embedding_robustness` | `results/paper/01_embedding_robustness` | Table `tab:emb`, section `sec:ablation` | `python archive/legacy_scripts/embedding_common_component_k_significance.py` | no |
| `02_retrieval_metrics` | `results/paper/02_retrieval_metrics` | Table `tab:sweep`, Table `tab:main` column Delta F1 | `python archive/legacy_scripts/cask_ablation.py` | no |
| `03_answer_quality` | `results/paper/03_answer_quality` | Table `tab:main`, Table `tab:criteria` | `python archive/legacy_scripts/paper_significance_and_mixture.py` | no |
| `04_token_cost` | `results/paper/04_token_cost` | Table `tab:main` token columns | `python archive/legacy_scripts/paper_significance_and_mixture.py` | no |
| `05_traffic_mixture` | `results/paper/05_traffic_mixture` | Tables `tab:mix` and `tab:mixk`, section `sec:mix` | `python archive/legacy_scripts/paper_significance_and_mixture.py` | no |
| `06_top350_correction` | `results/paper/06_top350_correction` | Appendix `app:cap` | `python -m cask show --experiment 06_top350_correction` | no |
| `07_per_query` | `results/paper/07_per_query` | Per-query rows behind Tables `tab:main`, `tab:criteria`, and `tab:hybrid` | `python -m cask show --experiment 07_per_query` | no |
| `08_hybrid_no_reranker` | `results/paper/08_hybrid_no_reranker` | Table `tab:hybrid`, section `sec:robust` | `python archive/legacy_scripts/hybrid_no_reranker_full.py` | yes |
| `09_judge_agreement` | `results/paper/09_judge_agreement` | Table `tab:judge`, lines 411-412 | `python archive/legacy_scripts/judge_agreement_cask_gpt.py` | yes |
| `10_annotation_agreement` | `results/paper/10_annotation_agreement` | Appendix `app:agree` | `python archive/legacy_scripts/annotation_agreement_gpt.py` | yes |
| `11_ablation` | `results/paper/11_ablation` | Table `tab:ablation` | `python archive/legacy_scripts/cask_ablation.py` | no |
| `12_reviewer_checks` | `results/paper/12_reviewer_checks` | Figure `fig:intuition`, Figure `fig:alpha`, Tables `tab:sweep` and `tab:mixk`, appendix `app:extra` | `python archive/legacy_scripts/cask_reviewer_checks.py` | no |
| `13_llm_k_baseline` | `results/paper/13_llm_k_baseline` | Query-only estimates, lines 445-446 and appendix line 523. Not a main-table baseline. | `python archive/legacy_scripts/llm_k_baseline.py` | yes |
| `14_multihop_rag` | `results/paper/14_multihop_rag` | Table `tab:external`, Table `tab:sweep` MultiHop row, section `sec:nohelp` | `python archive/legacy_scripts/multihop_rag_ir.py` | no |
| `15_graphrag_bench` | `results/paper/15_graphrag_bench` | Table `tab:external`, section `sec:nohelp` | `python archive/legacy_scripts/graphrag_bench_ir.py` | no |
| `16_subcorpus` | `results/paper/16_subcorpus` | Figure `fig:bcal`, section `sec:robust`, appendix `app:extra` | `python archive/legacy_scripts/subcorpus_analysis.py` | no |

NFCorpus is not in the manuscript. Its tables are in `archive/not_in_paper/17_nfcorpus/`.

Notes on each id are in the YAML file and in `.cursor/skills/verify-cask/features/`.
