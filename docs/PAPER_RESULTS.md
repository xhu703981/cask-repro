# Paper result map

The full chain is `python -m cask pipeline --config configs/primary_pipeline.yaml`. `--dry-run` resolves every stage. A real run writes under `results/runs/primary` and, because `overwrite_shipped` is false, leaves `results/paper/` as shipped. The historical commands below are the scripts that produced those shipped files. `src/cask` does not import them.

Regenerate the map with `python -m cask plan --dry-run`. That command also prints whether each input file is in the clone.

| Id | Shipped directory | Command | API if the historical script is run |
|---|---|---|---|
| `00_paper_formula` | `results/paper/00_key_tables` | `python -m cask estimate --config configs/experiments/00_paper_formula.yaml --output results/runs/00_paper_formula.csv` | no |
| `00_published_budgets` | `results/paper/00_key_tables` | `python -m cask estimate --config configs/experiments/00_published_budgets.yaml --output results/runs/00_published_budgets.csv` | no |
| `01_embedding_robustness` | `results/paper/01_embedding_robustness` | `python archive/legacy_scripts/embedding_common_component_k_significance.py` | no |
| `02_retrieval_metrics` | `results/paper/02_retrieval_metrics` | `python archive/legacy_scripts/cask_ablation.py` | no |
| `03_answer_quality` | `results/paper/03_answer_quality` | `python archive/legacy_scripts/paper_significance_and_mixture.py` | no |
| `04_token_cost` | `results/paper/04_token_cost` | `python archive/legacy_scripts/paper_significance_and_mixture.py` | no |
| `05_traffic_mixture` | `results/paper/05_traffic_mixture` | `python archive/legacy_scripts/paper_significance_and_mixture.py` | no |
| `06_top350_correction` | `results/paper/06_top350_correction` | `python -m cask show --experiment 06_top350_correction` | no |
| `07_per_query` | `results/paper/07_per_query` | `python -m cask show --experiment 07_per_query` | no |
| `08_hybrid_no_reranker` | `results/paper/08_hybrid_no_reranker` | `python archive/legacy_scripts/hybrid_no_reranker_full.py` | yes |
| `09_judge_agreement` | `results/paper/09_judge_agreement` | `python archive/legacy_scripts/judge_agreement_cask_gpt.py` | yes |
| `10_annotation_agreement` | `results/paper/10_annotation_agreement` | `python archive/legacy_scripts/annotation_agreement_gpt.py` | yes |
| `11_ablation` | `results/paper/11_ablation` | `python archive/legacy_scripts/cask_ablation.py` | no |
| `12_reviewer_checks` | `results/paper/12_reviewer_checks` | `python archive/legacy_scripts/cask_reviewer_checks.py` | no |
| `13_llm_k_baseline` | `results/paper/13_llm_k_baseline` | `python archive/legacy_scripts/llm_k_baseline.py` | yes |
| `14_multihop_rag` | `results/paper/14_multihop_rag` | `python archive/legacy_scripts/multihop_rag_ir.py` | no |
| `15_graphrag_bench` | `results/paper/15_graphrag_bench` | `python archive/legacy_scripts/graphrag_bench_ir.py` | no |
| `16_subcorpus` | `results/paper/16_subcorpus` | `python archive/legacy_scripts/subcorpus_analysis.py` | no |
| `17_nfcorpus` | `results/paper/17_nfcorpus` | `python archive/legacy_scripts/nfcorpus_ir.py` | no |

Notes on each id are in the YAML file and in `.cursor/skills/verify-cask/features/`.
