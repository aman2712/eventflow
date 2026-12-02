# EventFlow: predicting the next event

This is our AI2210 group project. Each of 6,500 simulated machines produces a timestamped stream of events (warnings, faults, maintenance) with sensor readings attached. Given the history so far, the task is to output a probability for each of the 14 possible next events. The score is multiclass Log Loss, and no pretrained models are allowed.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
make setup                 # installs requirements.txt and this package
```

Put `AI2210_EventFlow_Dataset.zip` in the repo root and run `make data`, or unzip the three CSVs into `data/raw/` yourself. The data is not tracked by git. `make test` runs the test suite, which takes about four minutes and needs the data.

## How the pipeline fits together

There is one pipeline and one command. Every model goes through the same steps:

1. `data.py` loads the CSVs. `splits.py` holds out whole sequences in 5 folds and cuts each held-out sequence into prefixes the way the test set was built.
2. `cleaning.py` cleans each fold, fitting everything it learns on that fold's training sequences only.
3. `features/` builds the inputs. `history.py` makes the feature table for the tree and linear models, `sequences.py` makes the padded arrays for the networks, and `fitted.py` holds two learned representations we tested and dropped.
4. A model from `models/` trains on the fold and returns probabilities for the validation prefixes. `cv.py` runs this for every fold.
5. `experiment.py` logs the run to `results/experiments.csv` and saves its out-of-fold predictions.

What to run is written in YAML. A model config in `configs/models/` says which model, with which settings, validated how. A study in `configs/studies/` is a set of runs that answers one question, such as "what is each input group worth to the GRU?"

```bash
python -m eventflow run configs/models/gru.yaml --seed 0      # cross-validate one model
python -m eventflow study configs/studies/gru_inputs.yaml     # run a study and write its table
python -m eventflow study configs/studies/gru_inputs.yaml --task 3   # just one of its runs
```

A study writes a table to `results/studies/<study>.csv`. Every row compares a variant with a reference on the same validation rows, as a paired difference in Log Loss with its standard error. Negative means the variant is better.

A run is saved under a fingerprint of its exact settings. If any study asks for a run that already exists, it is loaded instead of retrained. So rerunning a study after a crash only does the missing runs, and studies that share a model (the first GRU appears in four of them) share its runs. Add `--sample 300` to any command for a quick check on the first 300 sequences; those runs are kept apart from the real ones.

## Results so far

All scores are validation Log Loss on the five project folds (lower is better). Deep models are averaged over three seeds. The brief's simple baselines score about 1.81 (transition table) and 1.75 (template logistic regression) on the test set.

| model | Log Loss | config |
|---|---|---|
| GRU, tuned and slimmed | 1.4207 | `configs/models/gru.yaml` |
| Transformer with ALiBi attention | 1.4489 | `configs/models/transformer.yaml` |
| gradient boosting, tuned | 1.4547 | `configs/models/hgb.yaml` |
| logistic regression | 1.5201 | `configs/models/logreg.yaml` |
| 3-gram on events only | 1.6412 | `configs/models/ngram3.yaml` |
| transition table | 1.7706 | `configs/models/transition_table.yaml` |
| training prior | 2.1680 | `configs/models/prior.yaml` |

`python -m eventflow study configs/studies/final_models.yaml` puts all of these side by side on identical rows. It also scores a blend of the GRU with the trees, which looked about 0.003 better in an early check.

## What each study found

Each study's YAML says what it asks. The numbers below come from the run log.

| study | question | answer |
|---|---|---|
| `validation_design` | Which validation scheme should we select models on? | Scoring the L-30 cut plus two random cuts in 90-220 per held-out sequence. A classifier can't tell these prediction points from the test's (AUC 0.50 without positional features). Scoring every transition, as the template does, is easy to tell apart (AUC 0.72-0.79) and about 0.08 too pessimistic. |
| `feature_selection`, `feature_audit` | Which history features does the tree model need? | Recency, counts, the current event and sensor change help most. Transitions and time add nothing, so the model keeps 8 of the 10 groups. The HMM-regime and n-gram representations added nothing either. |
| `hgb_cleaning`, `deep_cleaning` | Burn-in and spike handling? | Trees skip training targets in the first 30 events (a different regime). The GRU does better training on every target (-0.0042 ± 0.0009). Turning spikes into missing values is within noise for both, and we keep it. |
| `hgb_settings_grid`, `feature_selection_tuned`, `hgb_followup`, `stage3_final` | Can tuning or re-selection improve the trees on a sample? | Slower learning helps a little. Re-selecting groups and trimming within them did not beat the full set. |
| `tuning_hgb`, `hgb_tuning_confirm` | Optuna-tuned gradient boosting | -0.0048 ± 0.0010 against the earlier settings, and -0.0043 on fresh folds, so the gain is real but small. |
| `logreg_strength` | How strong should the logistic regression's penalty be? | C = 0.1. It trails the trees by 0.065 on the same features, which is what the trees gain from combining them. |
| `model_comparison`, `tuning_gru` | Every baseline and the GRU, then a tuned GRU | The GRU beats the tuned trees by 0.03. Tuning to 256 units × 3 layers gains another 0.004; larger networks do worse. |
| `gru_inputs`, `gru_slim` | What is each GRU input worth? | Event codes matter most by far (+0.26 without them), then timing (+0.016) and sensors (+0.015). Static codes slightly hurt, so the final GRU drops them along with three groups that did nothing (-0.0017, holding on fresh folds). |
| `gru_vs_transformer` | Does attention beat recurrence here? | No. The Transformer trails the GRU by 0.022 on all five folds, though it beats the trees. It needed ALiBi's bias toward recent events; with learned positions it memorised. |

Temperature scaling changed no model by more than 0.0002, so the models are already calibrated and we don't apply it by default.

## Reproducing a result

Each number in the report comes from a study. Run that study locally, or on the cluster for the deep models and the full-data tree runs:

```bash
python -m eventflow study configs/studies/<study>.yaml
```

Every row of `results/experiments.csv` records the settings, the command and the git commit of its run. Rows from before the cleanup (runs 1-239) name the old scripts and configs, and their `git_commit` points to the code that produced them. The cleaned-up pipeline gives the same results as that code. On a 200-sequence sample we checked every model type, the feature-selection scores (leave one out, add back), the validation-design tables and a tuning trial, and all of them match to the last bit. The studies' tables in `results/studies/` appear as each study is rerun.

## Running on the cluster (Slurm)

Code is edited on a laptop, mirrored to the cluster with rsync, and jobs are submitted over ssh with `make`. This needs the university VPN, an ssh host alias (`mbzu-hpc` by default, or `HPC=<alias>`), a venv at `~/venvs/eventflow` on the cluster and the data uploaded once with `make hpc-data`.

```bash
make hpc STUDY=configs/studies/gru_inputs.yaml GPU=1    # a job array with one task per run
make hpc RUN="run configs/models/gru.yaml --seed 0" GPU=1
make hpc-status                                         # also hpc-logs JOB=<id>, hpc-cancel JOB=<id>
make hpc-pull                                           # merge the cluster's runs into results/
python -m eventflow study configs/studies/gru_inputs.yaml   # every run is found done; writes the table
```

`cluster/job.slurm` is the only job script. Our student QOS allows 2 running jobs and about 64 GB per user, and the rest wait in the queue. Commit before submitting, since runs log the commit they ran on.

## Layout

| path | what it holds |
|---|---|
| `src/eventflow/` | the pipeline; `python -m eventflow` is its command line (`cli.py`) |
| `configs/models/` | the final model of each family; `earlier/` has versions some studies compare against |
| `configs/studies/` | one YAML per study |
| `results/experiments.csv` | the run log: every run's score, settings, command and commit |
| `results/studies/`, `results/tuning/`, `results/validation_design/` | study tables and tuning trials |
| `notebooks/` | data exploration and the data audit (figures in `results/figures/`) |
| `cluster/` | the Slurm job and the run-log merge used by `make hpc-pull` |
| `tests/` | guards against leakage, plus checks of every model and study config |
| `report/` | the LaTeX report |

## Rules we follow

The test labels are used once, for the final evaluation, never for training or choosing anything. Anything learned from data (scalers, vocabularies, fill values) is fitted on the training part of each fold. Every feature at a position uses only that position and earlier ones, and the tests delete the future to check this.
