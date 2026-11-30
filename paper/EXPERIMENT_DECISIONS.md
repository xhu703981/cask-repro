# Active experiment decisions

## Matched-mean is not a baseline

Do not report a corpus-specific fixed K chosen to match the proposed method's observed mean K as a baseline. That value is only available after running the proposed selector, whereas the research problem is precisely how to select K when the appropriate value is unknown. Such a comparison is circular for deployment and does not represent an available competing method.

Historical matched-mean result files may remain as provenance, but they must be excluded from current paper tables, significance summaries, mixture analyses, and claims.

## Embedding robustness boundary

The primary K-only embedding robustness set is GTE-large-en-v1.5, BGE-M3, and GTE-multilingual-base: three capable long-context/no-instruction encoders. Qwen3 is retained as an asymmetric-instruction negative sensitivity result and is not counted in the primary three-model consistency claim. Jina-v2 is excluded from the paper because its weaker retrieval capability makes it an uninformative basis for the main robustness claim. These experiments do not include annotation, retrieval-metric, answer-generation, or answer-judging calls. Absolute K calibration across embedding models is not claimed to transfer until answer-quality evidence exists.
