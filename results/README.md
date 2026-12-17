# Results

Outputs of the frozen CiteGuard-RAG v2.2.0 evaluation reported in the paper. Everything in `stats/` can be recomputed from `runs/` and `human_check/` with the scripts in `src/citeguard/`.

## Layout

| Path | Contents |
|---|---|
| `runs/test/<dataset>/<run>/predictions.jsonl` | One record per test question: retrieved passages, raw and delivered answer, refusal flag, regeneration flags and the runtime check's per-sentence scores |
| `runs/test/<dataset>/<run>/independent.json` | Independent check (cross-encoder/nli-deberta-v3-base) entailment score for every sentence of every delivered answer |
| `runs/test/<dataset>/<run>/config.json` | Configuration the run used |
| `runs/dev/` | Development runs used to fit the calibrated-abstention model |
| `calibration.json` | Fitted calibrated-abstention model and threshold |
| `ablations_retrieval.csv` | Retrieval-only variants (Table on gold evidence in context) |
| `stats/` | Confirmatory tests (44, Holm-corrected), supplementary and exploratory analyses, descriptives |
| `stats/human_check/` | Human-check agreement and design-weighted estimates |
| `human_check/annotator_1.xlsx`, `annotator_2.xlsx` | Labels from the two annotators (annotator 1 is the first author, annotator 2 the external annotator) |
| `human_check/item_key.csv` | Maps each human-check item code to its dataset, generator, question, sampling weight and automatic outcomes |
| `superseded/` | First Claude Haiku 5.5 runs, in which reasoning used up the answer budget and many outputs were empty. Kept for the record and not reported as the model's performance |

Datasets are `housing` (tenant law), `privacyqa` and `cuad`. Runs are `main` (Mistral 7B), `claude_haiku`, `gpt_mini`, `qwen`, `validation_off`, `raw_generation`, `no_regeneration` and `validator_nli`.

## Recomputing the human-check figures

```bash
PYTHONPATH=src python -m citeguard.human_check \
    --key results/human_check/item_key.csv \
    --a1 results/human_check/annotator_1.xlsx \
    --a2 results/human_check/annotator_2.xlsx \
    --out results/stats/human_check
```
