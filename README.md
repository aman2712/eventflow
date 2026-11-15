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

## Frozen preprocessing and features (`pipeline-v1`)
Preprocessing and features are frozen (DECISIONS.md D14). Build every baseline and model on
`src/eventflow/pipeline.py` so all scores are comparable:

```python
from eventflow import pipeline
from eventflow.evaluate import cross_validate

res = cross_validate(my_fit_predict, pipeline.cv_settings("tree"))  # "deep" for sequence models
# inside my_fit_predict(fold): X = pipeline.tree_features(fold, rows)
```

Reference scores on this setup (validation Log Loss): tuned gradient boosting 1.4825
(`configs/stage3/hgb_tuned_full.yaml`), GRU 3-seed mean 1.4265 (`configs/stage3/gru_burn_in_none.yaml`).

## Reproducing results
_TODO: fill in once the pipeline is final._

## Running on the HPC (Slurm)
Code is edited on your laptop and synced to the cluster; jobs are submitted over ssh with
`make` targets (`Makefile`, bottom section). They need the university VPN and an ssh host
alias (default `mbzu-hpc`; override with `HPC=<alias>`), a venv at `~/venvs/eventflow` on the
cluster (`make setup` inside it) and the data in `~/projects/eventflow/data/raw` (`make hpc-data`).

| command | what it does |
|---|---|
| `make hpc-sync` | mirror the code to the cluster (never touches its `data/`, `results/oof/`, `logs/`) and point its git HEAD at your commit, so logged runs carry the right `git_commit` |
| `make hpc-train CONFIG=configs/x.yaml` | sync, then one cross-validated run (`cluster/train.slurm`) |
| `make hpc-seeds CONFIG=configs/x.yaml SEEDS="0 1 2"` | the same config with several model seeds (paired: folds never change) |
| `make hpc-followup` / `make hpc-stage3` | the Stage 3 feature study / every Stage 3 job (DECISIONS.md D11 to D13) |
| `make hpc-status`, `make hpc-logs JOB=<id>`, `make hpc-cancel JOB=<id>` | watch and manage jobs |
| `make hpc-pull` | merge runs logged on the cluster into `results/experiments.csv` (`cluster/merge_runs.py`, never overwrites), fetch `results/oof/` and `logs/` |

Student QOS limits seen on `ws-ia`: 2 running jobs, about 64 GB of memory and 24 to 32 CPUs per
user; extra jobs wait in the queue. Commit before submitting: runs log the commit they ran.

## Layout
| Path | Purpose |
|---|---|
| `src/eventflow/` | all pipeline code (data, splits, features, models, train, evaluate, generate) |
| `configs/` | one YAML per experiment/model |
| `notebooks/` | EDA and analysis figures only; no core logic |
| `results/experiments.csv` | experiment log (every run appends a row) |
| `cluster/` | Slurm job scripts and the run-log merge used by `make hpc-*` |
| `results/predictions/` | final test-set probabilities |
| `report/` | LaTeX sources and final PDF |

## Rules we follow
- Test labels are used for final evaluation only, never for training or tuning.
- Anything learned from data (scalers, encoders, vocabularies) is fitted on the training split only.
- Validation is grouped by `sequence_id` and cuts prefixes, so it never sees future events.
