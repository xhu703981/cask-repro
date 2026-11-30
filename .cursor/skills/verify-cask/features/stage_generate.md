# Generate stage

## Sub-features

- Fill the paper prompt with the question and the selected passages.
- Join passages with the separator from the generation config. Apply the character limit only when that field is not null.

## How to get to it (user POV)

The prompt is `configs/prompts/generate.txt`. The pipeline points at `configs/generation_script.yaml`, which records the runner's model, temperature, max_tokens, separator, and character limit. The command is `python -m cask generate --config configs/primary_pipeline.yaml --dry-run`.

## Driving it with the CLI

```
.venv/bin/python -m cask generate --config configs/primary_pipeline.yaml --dry-run
```

The text names `google/gemini-2.5-flash`, temperature 0, max_tokens 8192, and the context character limit. It does not call the API.

## Gotchas

`configs/generation.yaml` still has `max_tokens: null` because the manuscript does not state an output cap. The pipeline does not read that file. The smoke config also leaves max_tokens null and supplies the reply strings, so the stub client is the only caller. K is computed on the full dense scores. The generated context is the reranked list sliced to K.
