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

## Results

Our submission blends two models: 0.8 times the GRU's probabilities plus 0.2 times the tuned trees'. Both were refitted on all 6,500 training sequences, and the test labels were read once, at the end, to score them.

| model | test Log Loss (900 prefixes) | validation Log Loss | config |
|---|---|---|---|
| blend: 0.8 GRU + 0.2 trees | 1.4466 | 1.4180 | `configs/studies/submission.yaml` |
| GRU, tuned and slimmed | 1.4544 | 1.4207 | `configs/models/gru.yaml` |
| gradient boosting, tuned | 1.4653 | 1.4547 | `configs/models/hgb.yaml` |
| Transformer with ALiBi attention | | 1.4489 | `configs/models/transformer.yaml` |
| logistic regression | | 1.5201 | `configs/models/logreg.yaml` |
| 3-gram on events only | | 1.6412 | `configs/models/ngram3.yaml` |
| transition table | | 1.7706 | `configs/models/transition_table.yaml` |
| training prior | | 2.1680 | `configs/models/prior.yaml` |

Only the submission and its two parts were scored on the test set; the other models were compared on validation alone, so the test labels never influenced a choice. For comparison, the brief's simple baselines score about 1.81 (transition table) and 1.75 (template logistic regression) on the test set. Validation scores are on the five project folds (19,500 prefixes), with the GRU and Transformer averaged over three seeds.

Each test score has a standard error of about 0.044, so with only 900 prefixes the test set ranks the models in the same order as validation but can't separate them as sharply. Paired on the same test rows, the blend beats the GRU by 0.0078 ± 0.0027. The GRU against the trees is -0.011 ± 0.012 on the test set, too close to call there; on validation the GRU wins by 0.034 ± 0.0025, in all five folds.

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
| `final_models`, `submission` | Which model do we submit? | The GRU beats every other model. Blending in 20% of the trees' probabilities helps on every fold (-0.0027 ± 0.0005); the weight was chosen on four folds and scored on the fifth, and came out at 0.8 each time. The trees seem to add a slightly different view of the same history. |
| `error_analysis` | Where does the GRU lose? | It is well calibrated (calibration error 0.008, and its average uncertainty matches its loss), so most of what's left is genuine uncertainty. MAINTENANCE_CHECK alone is 15% of the loss. Rare events such as PRESSURE_WARNING and CONTROL_ALERT are almost never predicted. A repeat of the current event is easy (loss 0.58); a change is hard (1.98), and that's where the GRU gains most over the trees. |
| `generation` | Can the GRU generate realistic event sequences? | An events-only GRU sampled 10 continuations of 30 events from each of 1,300 held-out prefixes. Its event, bigram and run-length statistics are nearly as close to the real endings as another set of real sequences is, and it beats a 3-gram on every measure, most clearly on how far back an event last occurred. Greedy decoding collapses into repeats. Its 10-event windows appear in the training data about as often as real ones do (33% against 31%), so it isn't copying. Without sensor and timing inputs the same GRU scores 0.03 worse as a predictor. |

Temperature scaling changed no model by more than 0.0002, so the models are already calibrated and we don't apply it by default.

## Reproducing the final result

Everything after step 1 runs through `python -m eventflow`. The deep models want a GPU, so steps 2 and 4 are best run on the cluster (see below); steps 3 and 5 only read saved predictions and run anywhere in a minute.

```bash
make setup && make data                                              # 1. install, unzip the data
python -m eventflow study configs/studies/final_models.yaml          # 2. every final model on the same folds (11 runs, about 1.5 hours on the cluster)
python -m eventflow study configs/studies/error_analysis.yaml        # 3. error analysis of the GRU
python -m eventflow study configs/studies/generation.yaml            # 4. the generation study (a few minutes on a GPU)
python -m eventflow study configs/studies/submission.yaml            # 5. refit on all training data, write and score the test predictions
```

Step 5 needs step 2's saved predictions to choose the blend weight, and it refits four models on all the training data (three GRU seeds and the trees, about an hour in all, mostly the trees). Its outputs go to `results/predictions/`: `test_probabilities.csv` (one row per test sequence, one column per event), `test_scores.csv` and `blend_weight.csv`.

Any other number in this README comes from the study named next to it, and runs the same way. Every row of `results/experiments.csv` records the settings, the command and the git commit of its run. Rows from before the cleanup (runs 1-239) name the old scripts and configs, and their `git_commit` points to the code that produced them. The cleaned-up pipeline gives the same results as that code. On a 200-sequence sample we checked every model type, the feature-selection scores (leave one out, add back), the validation-design tables and a tuning trial, and all of them matched to the last bit. Rerunning `final_models` on the full data then reproduced every logged score exactly.

## Running on the cluster (Slurm)

Code is edited on a laptop, mirrored to the cluster with rsync, and jobs are submitted over ssh with `make`. This needs the university VPN, an ssh host alias (`mbzu-hpc` by default, or `HPC=<alias>`), a venv at `~/venvs/eventflow` on the cluster and the data uploaded once with `make hpc-data`. The cluster's Python can't build a normal venv, so create it with `uv venv` and install torch built for CUDA 12.8 (`--index-url https://download.pytorch.org/whl/cu128`), which is what the GPU nodes' driver supports.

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
| `results/predictions/` | the final test probabilities and their scores |
| `results/studies/`, `results/error_analysis/`, `results/generation/` | comparison tables, the error analysis, the generation diagnostics and example continuations |
| `results/tuning/`, `results/validation_design/` | tuning trials and the validation-design tables |
| `notebooks/` | data exploration and the data audit (figures in `results/figures/`) |
| `cluster/` | the Slurm job and the run-log merge used by `make hpc-pull` |
| `tests/` | guards against leakage, plus checks of every model and study config |
| `report/` | the LaTeX report |

## Rules we follow

The test labels are used once, for the final evaluation, never for training or choosing anything. Anything learned from data (scalers, vocabularies, fill values) is fitted on the training part of each fold. Every feature at a position uses only that position and earlier ones, and the tests delete the future to check this.
