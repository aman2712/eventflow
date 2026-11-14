# Design decisions

So why is the pipeline built the way it is? Every choice below has a decision, the evidence behind it, where that evidence lives, and what would make us change it. When a decision changes, add a new entry rather than editing the old one, so the history stays readable for the report and the oral exam.

All numbers are reproducible: the audit and EDA notebooks regenerate the data findings, `python -m eventflow.validation_study` regenerates the validation study, and `results/experiments.csv` logs every run with its settings.

**How the test set is used.** The test labels (`eventflow_test_labels.csv`) are for the final evaluation only, as the brief requires. No decision in this file was taken by looking at test-label performance. The audit notebook does print the test label mix next to training mixes, but only as a description of the data; D1 rests on evidence from training data and the test *inputs* alone.

---

## D1. Validation scheme: select on L − 30 cutoffs plus random cutoffs in 90–220, 5 folds by sequence

**Decision.** Split sequences into 5 folds by `sequence_id` (`splits.make_folds`). On held-out sequences, score:
- **`test_like_plus`** for model selection and tuning: the cutoff at prefix length L − 30, plus two random cutoffs with prefix length in [90, min(220, L − 1)] (`splits.make_cutoffs`, `splits.prediction_rows`);
- **`test_like`** (the L − 30 cutoff only) as the headline validation number, because it copies the test construction exactly.

Compare models with paired differences on the same rows (`metrics.paired_difference`), using the pooled 5-fold score.

**Evidence** (`notebooks/04_validation_design.ipynb`, `results/validation_design/`, run IDs in `results/experiments.csv` under `validation_design/*`):

| scheme | adversarial AUC vs test inputs (all / no positional features) | score bias vs `test_like` | mean SE | fold-to-fold sd | ranking vs `test_like` (Kendall τ) |
|---|---|---|---|---|---|
| `all_transitions` (template split) | 0.763 / 0.720 | +0.075 to +0.085 | 0.0053* | 0.009 | 0.87 |
| `random_any` | 0.786 / 0.757 | +0.074 to +0.091 | 0.0160 | 0.047 | 1.00 |
| `test_like` | **0.487 / 0.502** | 0 | 0.0159 | 0.029 | 1.00 |
| `test_like_plus` | 0.551 / **0.503** | −0.001 to +0.007 | **0.0092** | **0.020** | **1.00** (τ between folds 1.00) |

\* Its standard error looks small, but it treats several correlated transitions from the same sequence as independent, so it understates the true uncertainty.

What this says, in plain words:
- A classifier cannot tell `test_like` prediction points from real test prediction points (AUC 0.487, chance is 0.5). `test_like_plus` only differs in *where* the extra cutoffs sit; drop the positional features and it is indistinguishable too (0.503). The two schemes that score the whole sequence are easy to tell apart from the test (AUC 0.76–0.79), and still are with positional features removed (0.72–0.76), because they include the start-up regime (D2).
- Those two schemes are pessimistic by about 0.08 nats for every model, and the template split even flips which n-gram context length looks best (order 2 beats order 4 under `all_transitions`, the reverse under `test_like`). That is exactly the kind of tuning decision validation exists for.
- `test_like_plus` gives the same scores as `test_like` (within 0.007), ranks the six models identically on every fold, and has about 40% lower standard error. Paired comparison makes it sharper still: HGB-history beats the 3-gram by 0.150 nats with a paired SE of 0.004, against an unpaired SE of 0.013.

**Would change if:** the brief or teaching team says the test cut is something else, or a later model shows a ranking disagreement between `test_like` and `test_like_plus` (then select on `test_like` alone and accept the noise).

## D2. Do not fit on targets inside the first 30 events (burn-in)

**Decision.** Training targets come only from positions ≥ 30 (`splits.BURN_IN`); the first 30 events stay in the history as context. Validation never scores there (D1 makes that automatic).

**Evidence** (`notebooks/02_data_audit.ipynb`, section 4a): in the first 30 events RECOVERY is 8.6% of next events against 30.2% afterwards; the next-event mix there sits far from everything after it (JS 0.054 vs 0.001). It is 16% of all training transitions, and every test prefix is at least 90 events long.

**Revised evidence** (`notebooks/06_eda_validity_checks.ipynb`, section 4): the start-up regime fades out gradually and doesn't end at 30. Comparing the next-event mix in 5-event windows with positions 100–200, it is still 46× the noise level at event 30 and settles around event 65 (200-sample bootstrap over systems: 95% interval 45–70). So 30 is a convenient cut that keeps some of the transient in training. Validation is unaffected, since test prefixes start at 90.

**Status:** decided; 30 stays the default. Controlled ablations on the D8 gradient-boosting model, each a paired difference against cut-off 30 on identical validation rows, with the same number of training rows (120,000):

| burn-in cut-off | validation Log Loss | vs 30 |
|---|---|---|
| none (`configs/hgb_selected_no_burn_in.yaml`) | 1.4928 | +0.0013 ± 0.0020 |
| **30** (`configs/hgb_selected.yaml`) | **1.4916** | |
| 60 (`configs/hgb_selected_burn_in_60.yaml`) | 1.4927 | +0.0012 ± 0.0020 |

Both directions are within noise. The transient is real, but this model barely reacts to it, because its history features already show that a row is early in its sequence. So the rule is a safeguard rather than a measurable gain for trees. Repeat the 30-vs-60 comparison for the deep models, which read whole sequences from event 0 and may react more.

## D3. Drop `telemetry_ch_1`–`_4` and `subsystem`; keep `operator_group` and `shift_code` out of default features

**Decision.** `cleaning.NOISE_SENSORS` and `cleaning.REDUNDANT_COLUMNS` are removed by `Cleaner`; `features.py` does not use `operator_group` or `shift_code`.

**Evidence** (audit sections 2c, 3a, 3b): the four telemetry channels explain < 0.001 of the variance of the current and the next event, and correlate with no other sensor (|ρ| ≤ 0.018). `subsystem` is a deterministic relabelling of `event_type` (Cramér's V = 1.000). `operator_group` and `shift_code` add −0.0002 and −0.0007 nats over the current event.

**Re-checked** (`06`, section 7): a non-linear model (gradient boosting on levels and one-step changes) gets *worse* with the telemetry channels (+0.012 nats) and with `operator_group`/`shift_code` (+0.006); system-average telemetry doesn't correlate with the event mix (|ρ| ≤ 0.013).

**Status:** decided and confirmed. Adding all six columns back to the full feature set changes validation Log Loss by +0.0005 ± 0.0011, so they do not help (D8).

## D4. Sensor spikes become missing values; no clipping to physical ranges

**Decision.** `Cleaner` sets |robust z| > 6 (train-fitted median/IQR) to missing, forward-fills, keeps an `n_spikes` count, and clips to the training 0.1/99.9 percentiles. Negative `coolant_flow`, `efficiency_estimate` and `acoustic_level` values are kept.

**Evidence** (audit 1d, 2a, 2b): spikes hit 1.18% of rows, 99.6% of them one sensor at a time, at a flat rate across events (1.07–1.24%), so they behave like glitches. The threshold is a sensible floor (`06`, section 8): at 4σ a neighbouring row also spikes 36% of the time (real excursions), at 6σ only 14%, and the single-sensor share stays at 98–99.8% across thresholds 4–10. The "impossible" negatives behave like signal: negative `coolant_flow` is 45.9% of COOLING_FAULT rows against 2.6% of ROUTINE_CHECK rows.

**Status:** decided. Controlled ablation on the D8 gradient-boosting model (`configs/hgb_selected_no_spike_handling.yaml`): keeping the spikes gives 1.4923 against 1.4916, +0.0007 ± 0.0010, within noise. That is expected, because tree splits are insensitive to a few extreme values and the D8 features barely use sensors. The step matters for the neural networks, where raw spikes would dominate the gradients, so it stays in the pipeline and is ablated again there.

## D5. Missing values: causal forward-fill with masks, probe fusion, no dropped rows

**Decision.** Per-sensor missing masks, forward-fill inside the sequence, training median only before the first valid reading, fused temperature/vibration probes (nan-mean) plus a probe-disagreement feature.

**Evidence** (audit 1c): 19.5% of rows miss at least one sensor, so dropping rows is not an option; cells drop independently, in runs of at most 4 rows; the two probes of a pair are both missing in only ~300 rows.

## D6. Class imbalance is handled through calibration, not resampling

**Decision.** No over- or under-sampling. Calibrate (temperature scaling fitted on out-of-fold predictions) and report per-class NLL (`metrics.per_class_nll`).

**Evidence** (audit 3d): RECOVERY to CONTROL_ALERT is 29:1. Resampling changes the class priors the model learns, which directly worsens Log Loss.

## D7. Every feature is causal, and every fitted statistic comes from the training fold

**Decision.** Enforced by tests: `tests/test_cleaning.py::test_cleaner_is_causal` and `tests/test_pipeline.py::test_history_features_are_causal` fail if any output for a prefix changes when the future is deleted. `Cleaner.fit` is called on training folds only (see `validation_study.py`).

**Evidence:** the audit found no leakage in the raw data (section 3c); the main risk is in our own code, for example a whole-sequence mean, which is why it is tested rather than promised.

## D8. The classical model uses three feature groups: `current`, `counts`, `recency`

**Decision.** The gradient-boosting model uses only the `current`, `counts` and `recency` groups of `features.py` (101 columns; `configs/hgb_selected.yaml`). The other groups stay in `features.py`, documented, as representations that were tested and not kept.

**Evidence** (`python -m eventflow.feature_study`, `results/features/`, `notebooks/07_feature_study.ipynb`, runs `features/*` in `results/experiments.csv`). All numbers are 5-fold pooled Log Loss under `test_like_plus`, compared as paired differences on identical rows; "helps" means removing the group costs more than 2 paired standard errors.

| Step | Result |
|---|---|
| Full set, 10 groups, 218 columns | 1.4906 |
| Leave one group out | only `counts` (+0.0072 ± 0.0015) and `recency` (+0.0048 ± 0.0014) clearly help; every other group is within ±0.0013, below 2 SE |
| Backward elimination | removed `decay`, `sensor_trend`, `sensor_baseline`, `lags`, `transitions`, `sensor_change`, `time`, in that order; stopped at `current` (+0.0069 ± 0.0016) |
| Selected set, 3 groups, 101 columns | 1.4916 (full minus selected: within noise) |
| Fresh fold seed (2026) | selected 1.4930, full 1.4926; difference +0.0004 ± 0.0018, so the selection is not an artefact of one split |
| Audit-dropped columns added back | +0.0005 ± 0.0011 (no gain), which confirms D3 |

What this says: for a tree model, the next event is driven by the structure of the event history, meaning which events happened recently and how long ago each type last occurred. Fading counts, lags and the machine's own transition habits carry the same information again in another form. Sensor history and timing add nothing measurable on top. These are the "features that did not help" the brief asks the report to discuss.

**Caveats.** Selection was done at group level and at fixed gradient-boosting hyperparameters. `current` was kept as a whole group, so it still contains the current sensor readings.

**Would change if:** tuning the gradient-boosting model (Stage 3) changes which groups help, or the deep models find value in sensors or timing that the trees cannot use. The sequence inputs (`sequences.py`) therefore keep the sensor and timing channels, so the same question can be asked of the deep models.

## D10. Deep models train on every target (no burn-in); spike handling stays

**Decision.** For the GRU (`models/gru.py`), drop the burn-in rule of D2: train on targets from position 1 (`burn_in: null`). Keep D4's spike handling as the default; it is neither helpful nor harmful for the GRU. D2 stays in force for the gradient-boosting model, where it was within noise either way. Validation is unchanged: it still scores only the test-like cut-offs (D1).

**Evidence** (`python -m eventflow.train --config configs/stage3/gru_*.yaml --seed {0,1,2}`, summarised by `python -m eventflow.deep_ablation` in `results/stage3/deep_cleaning_ablation.csv`; runs `stage3/deep_cleaning*` in `results/experiments.csv`). A network's own training noise is large compared with these effects, so each setting was trained with 3 seeds on the same folds and the same validation rows. Differences are paired against the reference GRU (burn-in 30, spikes set to missing):

| GRU setting | Log Loss (seeds 0 / 1 / 2) | 3-seed ensemble | ensemble vs reference | per-seed mean (sd) |
|---|---|---|---|---|
| reference (`gru_base`) | 1.4409 / 1.4424 / 1.4434 | 1.4307 | | |
| no burn-in (`gru_burn_in_none`) | 1.4362 / 1.4386 / 1.4395 | **1.4265** | **−0.0042 ± 0.0009** | −0.0041 (0.0006) |
| burn-in 60 (`gru_burn_in_60`) | 1.4447 / 1.4468 / 1.4482 | 1.4345 | +0.0038 ± 0.0009 | +0.0043 (0.0005) |
| spikes kept (`gru_no_spike_handling`) | 1.4400 / 1.4432 / 1.4427 | 1.4302 | −0.0005 ± 0.0005 | −0.0003 (0.0009) |

What this says:
- **The burn-in effect is real for the GRU, and it runs the opposite way to D2's worry.** Every seed improves without burn-in and gets worse with a cut at 60. The effect is about 4 paired SEs and about 7 times the seed-to-seed spread, and it is monotone (60 < 30 < none). The network reads position directly (a `position` channel) and carries the start-up regime in its hidden state, so the early targets do not mislead it. They are 16% more training signal, and they teach the recurrent state how a sequence begins, which every test prefix also starts with.
- **Spike handling makes no measurable difference** (within both the paired SE and the seed spread). The encoder already clips scaled inputs to ±5 (`sequences.CLIP`), which bounds what a spike can do to a gradient. D4 stays, as the safer default and for consistency with the trees.
- **The GRU is already the strongest model.** A single GRU (about 1.442) beats the tuned-before-Stage-3 gradient-boosting model (1.4916, D8) by about 0.05, and averaging 3 seeds gains another 0.011.

**Would change if:** a larger or attention-based model reacts differently to the start-up regime (repeat the 3-seed comparison), or a test-time check shows early-sequence training hurts prefixes near length 90.

---

## Log of runs behind these decisions

| experiment (in `results/experiments.csv`) | produced by |
|---|---|
| `eda/ngram_order_sweep`, `eda/quick_hgb_ablation` | `notebooks/03_eda_deep_dive.ipynb` (rows backfilled from `results/eda/*.csv`) |
| `validation_design/adversarial`, `validation_design/scores` | `python -m eventflow.validation_study` |
| `eda/hmm_states` | `notebooks/05_eda_sequence_dynamics.ipynb` |
| `eda/benchmark_sanity` (plus the claims register in `results/validity/`) | `notebooks/06_eda_validity_checks.ipynb` |
| `baseline` | `python -m eventflow.train --config configs/{ngram4,hgb_history}.yaml` |
| `features/full`, `features/leave_one_out`, `features/add_back`, `features/selected`, `features/fresh_*` | `python -m eventflow.feature_study` |
| `features/cleaning` | `python -m eventflow.train --config configs/hgb_selected*.yaml` |
