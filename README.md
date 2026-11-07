# EventFlow: Temporal Event Prediction

AI2210 group project. Predict the next event class (14 classes) from a timestamped
event history; evaluated with multiclass Log Loss. No pretrained models.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # or: uv venv && source .venv/bin/activate
make setup
```

## Data
Place `AI2210_EventFlow_Dataset.zip` in the repo root and run `make data`, or unzip the
three CSVs into `data/raw/`. Data is not tracked by git.

## Reproducing results
_TODO: fill in once the pipeline is final._

## Layout
| Path | Purpose |
|---|---|
| `src/eventflow/` | all pipeline code (data, splits, features, models, train, evaluate, generate) |
| `configs/` | one YAML per experiment/model |
| `notebooks/` | EDA and analysis figures only; no core logic |
| `results/experiments.csv` | experiment log (every run appends a row) |
| `results/predictions/` | final test-set probabilities |
| `report/` | LaTeX sources and final PDF |

## Rules we follow
- Test labels are used for final evaluation only, never for training or tuning.
- Anything learned from data (scalers, encoders, vocabularies) is fitted on the training split only.
- Validation is grouped by `sequence_id` and cuts prefixes, so it never sees future events.
