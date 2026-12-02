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

Both directions are within noise. The transient is real, but this model barely reacts to it, because its history features already show that a row is early in its sequence. So the rule is a safeguard rather than a measurable gain for trees.

**On all rows** (the D10 model, about 810,000 training rows per fold): no burn-in −0.0007 ± 0.0011 (within noise), cut-off 60 **+0.0023 ± 0.0011** (worse, just over 2 SE, because it throws away 30 more training targets per sequence). 30 stays. Repeat the 30-vs-60 comparison for the deep models, which read whole sequences from event 0 and may react more.

## D3. Drop `telemetry_ch_1`–`_4` and `subsystem`; keep `operator_group` and `shift_code` out of default features

**Decision.** `cleaning.NOISE_SENSORS` and `cleaning.REDUNDANT_COLUMNS` are removed by `Cleaner`; `features.py` does not use `operator_group` or `shift_code`.

**Evidence** (audit sections 2c, 3a, 3b): the four telemetry channels explain < 0.001 of the variance of the current and the next event, and correlate with no other sensor (|ρ| ≤ 0.018). `subsystem` is a deterministic relabelling of `event_type` (Cramér's V = 1.000). `operator_group` and `shift_code` add −0.0002 and −0.0007 nats over the current event.

**Re-checked** (`06`, section 7): a non-linear model (gradient boosting on levels and one-step changes) gets *worse* with the telemetry channels (+0.012 nats) and with `operator_group`/`shift_code` (+0.006); system-average telemetry doesn't correlate with the event mix (|ρ| ≤ 0.013).

**Status:** decided and confirmed. Adding all six columns back to the full feature set changes validation Log Loss by +0.0005 ± 0.0011, so they do not help (D8). On all rows the same check gives +0.0001 ± 0.0007 (D10).

## D4. Sensor spikes become missing values; no clipping to physical ranges

**Decision.** `Cleaner` sets |robust z| > 6 (train-fitted median/IQR) to missing, forward-fills, keeps an `n_spikes` count, and clips to the training 0.1/99.9 percentiles. Negative `coolant_flow`, `efficiency_estimate` and `acoustic_level` values are kept.

**Evidence** (audit 1d, 2a, 2b): spikes hit 1.18% of rows, 99.6% of them one sensor at a time, at a flat rate across events (1.07–1.24%), so they behave like glitches. The threshold is a sensible floor (`06`, section 8): at 4σ a neighbouring row also spikes 36% of the time (real excursions), at 6σ only 14%, and the single-sensor share stays at 98–99.8% across thresholds 4–10. The "impossible" negatives behave like signal: negative `coolant_flow` is 45.9% of COOLING_FAULT rows against 2.6% of ROUTINE_CHECK rows.

**Status:** decided. Controlled ablation on the D8 gradient-boosting model (`configs/hgb_selected_no_spike_handling.yaml`): keeping the spikes gives 1.4923 against 1.4916, +0.0007 ± 0.0010, within noise. That is expected, because tree splits are insensitive to a few extreme values and the D8 features barely use sensors. The step matters for the neural networks, where raw spikes would dominate the gradients, so it stays in the pipeline and is ablated again there. On all rows, where the model also uses the sensor-history groups, keeping the spikes costs +0.0015 ± 0.0008 (1.9 SE, borderline; D10): the same direction, now close to significant.

## D5. Missing values: causal forward-fill with masks, probe fusion, no dropped rows

**Decision.** Per-sensor missing masks, forward-fill inside the sequence, training median only before the first valid reading, fused temperature/vibration probes (nan-mean) plus a probe-disagreement feature.

**Evidence** (audit 1c): 19.5% of rows miss at least one sensor, so dropping rows is not an option; cells drop independently, in runs of at most 4 rows; the two probes of a pair are both missing in only ~300 rows.

## D6. Class imbalance is handled through calibration, not resampling

**Decision.** No over- or under-sampling. Calibrate (temperature scaling fitted on out-of-fold predictions) and report per-class NLL (`metrics.per_class_nll`).

**Evidence** (audit 3d): RECOVERY to CONTROL_ALERT is 29:1. Resampling changes the class priors the model learns, which directly worsens Log Loss.

## D7. Every feature is causal, and every fitted statistic comes from the training fold

**Decision.** Enforced by tests: `tests/test_cleaning.py::test_cleaner_is_causal` and `tests/test_pipeline.py::test_history_features_are_causal` fail if any output for a prefix changes when the future is deleted. `Cleaner.fit` is called on training folds only (see `validation_study.py`).

**Evidence:** the audit found no leakage in the raw data (section 3c); the main risk is in our own code, for example a whole-sequence mean, which is why it is tested rather than promised.

## D8. The classical model uses three feature groups: `current`, `counts`, `recency` (superseded by D9)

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

## D9. The classical model uses all ten feature groups, trained on every eligible row (groups superseded by D10)

**Decision.** Supersedes D8. The gradient-boosting model uses all ten default groups of `features.py` (218 columns) and trains on every eligible row of the training folds (about 810,000 per fold), not a 120,000-row sample (`configs/hgb_full_all_rows.yaml`).

**Why D8 changed.** The feature study ran on a 120,000-row sample per fold, about 15% of the eligible rows, to keep 60 model fits affordable. An audit retrained both feature sets on all rows (runs `features/data_size` in `results/experiments.csv`). Paired differences on identical validation rows:

| comparison | difference | |
|---|---|---|
| selected groups, all rows vs 120,000 rows | −0.0272 ± 0.0018 | more data is by far the largest gain found so far |
| all ten groups vs selected, both on all rows | **−0.0060 ± 0.0014** | the ten groups win in every fold |
| the same, on `test_like` rows only | −0.0019 ± 0.0024 | same direction, noisier |

| model (all rows) | `test_like_plus` | `test_like` |
|---|---|---|
| selected groups | 1.4644 | 1.4546 |
| all ten groups | **1.4584** | **1.4526** |

What this says: with a small sample, the trees can only learn the strongest signals (recent counts and time since each event), so the subtler groups (sensors, lags, decay) look useless. With seven times more rows several of them pay off (D10). Group-level conclusions drawn on the 120,000-row sample therefore do not carry over, and D8's evidence table is kept only as the record of that first study.

**Status:** decided. The per-group study and the cleaning ablations were redone on all rows; see D10.

## D10. The classical model uses eight feature groups (195 columns): all but `transitions` and `time`

**Decision.** The gradient-boosting model uses `current`, `lags`, `counts`, `decay`, `recency`, `sensor_change`, `sensor_baseline` and `sensor_trend`, trained on all rows (`configs/hgb_stage2.yaml`, the starting point for Stage 3). The HMM regime and n-gram features stay in `fitted_features.py` as representations that were tested and not kept.

**Evidence** (`sbatch slurm/feature_audit.sh` on the HPC, runs `features/all_rows_*` 80–99 in `results/experiments.csv`, `notebooks/07_feature_study.ipynb` section 5). Each variant changes one thing in the full ten-group model (1.4588 on this run); the difference is paired on identical validation rows, and positive means the variant is worse.

| question | variant | difference | |
|---|---|---|---|
| leave one out | without `recency` | **+0.0078 ± 0.0011** | helps |
| | without `counts` | **+0.0057 ± 0.0012** | helps |
| | without `current` | **+0.0022 ± 0.0010** | helps |
| | without `sensor_change` | **+0.0020 ± 0.0009** | helps |
| | without `decay`, `lags`, `sensor_baseline`, `sensor_trend` | +0.0016, +0.0010, +0.0008, +0.0008 (SE 0.0008–0.0010) | small, below 2 SE |
| | without `transitions`, `time` | −0.0001, −0.0001 | nothing |
| joint drop | without the three sensor groups | **+0.0043 ± 0.0011** | the sensor groups overlap; together they clearly help |
| | without `transitions` and `time` | +0.0007 ± 0.0009 | nothing, so both go |
| added representation | + HMM regime probabilities (22 columns) | −0.0002 ± 0.0010 | nothing |
| | + out-of-fold 4-gram probabilities (14 columns) | −0.0001 ± 0.0011 | nothing |
| | + the columns the audit dropped | +0.0001 ± 0.0007 | nothing (D3) |
| cleaning | no burn-in / burn-in 60 | −0.0007 ± 0.0011 / **+0.0023 ± 0.0011** | 30 stays (D2) |
| | keep sensor spikes | +0.0015 ± 0.0008 | borderline worse (D4) |

The eight-group model scores 1.4595 against 1.4588 for all ten (run 98), a difference within noise, with 23 fewer columns.

What this says: the next event is driven first by the structure of the history (time since each event type, recent counts, the current event), then by how the sensors are moving. The machine's own transition habits and the clock add nothing the other groups do not already carry, and the HMM and n-gram models know nothing the trees cannot already see. These are the "features that did not help" for the report. Leave-one-out understates groups that overlap, which is why the sensor groups are kept as a block and why the two weak groups were confirmed by dropping them together.

**Would change if:** Stage 3 tuning changes which groups help, or the deep models find value in the transition or timing channels (`sequences.py` keeps them).

## D11. Temperature scaling is implemented and checked, but no current model needs it

**Decision.** D6 named temperature scaling as the fix for class imbalance. It is now implemented (`calibration.py`): the temperature for each fold is fitted on the other folds' out-of-fold predictions, so the calibrated score is honest. `calibrate: true` in a config logs a second, calibrated run (`train.py`). Every model trained so far is already calibrated to within 1%, so calibration changes nothing measurable and is **not** applied by default. Keep checking it on every new model family, and fit it once on all out-of-fold predictions before writing final test probabilities.

**Evidence** (runs with model `*+temperature` and experiment `stage3/calibration` in `results/experiments.csv`; `results/stage3/calibration_hgb.csv`). Differences are paired, calibrated minus raw, on identical rows:

| model | temperature on all OOF | Log Loss raw → calibrated | paired difference |
|---|---|---|---|
| 3-gram (`configs/stage3/ngram3_calibrated.yaml`) | 1.014 | 1.6412 → 1.6411 | −0.0001 ± 0.0001 |
| gradient boosting, D8 | 1.001 | 1.4916 → 1.4916 | +0.0001 ± 0.0000 |
| gradient boosting, Stage 3 study final | 0.994 | 1.4880 → 1.4881 | +0.0000 ± 0.0001 |
| GRU, 12 runs (4 settings × 3 seeds) | 0.990 to 1.009 | | −0.0000 to +0.0002 |

What this says: models trained on Log Loss with early stopping on held-out data (the GRU, the gradient boosting), or with a Bayesian back-off (the n-gram), come out calibrated on their own, so a single temperature has nothing to correct. The imbalance cost the EDA found (four rare classes, 11% of the 3-gram's loss) is a lack of signal, not miscalibration, which matches EDA.md section 8.

**Would change if:** a model trained differently (bigger networks without early stopping, ensembles of mismatched models, class-weighted training) shows a temperature away from 1, or the final blend of models does.

## D12. Deep models train on every target (no burn-in); spike handling stays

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

## D13. Tuned gradient boosting on all ten groups replaces the D8 three-group model; no new groups

**Decision.** The classical model is gradient boosting with the tuned settings (learning rate 0.03, up to 1,000 iterations with early stopping, 31 leaves, 80 samples per leaf, L2 1.0, **half of the features sampled per split**) on **all ten default groups** (`configs/stage3/hgb_tuned_full.yaml`). This supersedes D8's selection of `current`, `counts` and `recency`. The two fold-fitted groups (HMM regimes, stacked 3-gram; `fitted_features.py`) are not used. The GRU of D12 is the stronger model overall; this is the best classical model to compare it with and blend it with.

**Evidence** (`python -m eventflow.feature_followup`, about 3.4 h on 24 cores; tables in `results/stage3/`; runs `stage3/*` in `results/experiments.csv`). Same validation as D8: 5 folds, `test_like_plus`, 120,000 fit rows per fold, paired differences on identical rows.

| Step | Result |
|---|---|
| Tuning (12 settings, `tuning.csv`) | One setting won on both sets: −0.0042 ± 0.0011 on the D8 set, −0.0067 ± 0.0011 on the full set. Feature sampling (`max_features 0.5`) was the decisive change; more leaves, much smaller leaves or a high learning rate made things worse. |
| Leave one group out at tuned settings (`leave_one_out_tuned.csv`) | Now four groups pass the 2-SE bar: `counts` +0.0070, `recency` +0.0063, `current` +0.0023, `sensor_change` +0.0021. Under D8's settings only the first two did. |
| Backward elimination at tuned settings (`elimination_path_tuned.csv`) | Removed `transitions`, `lags`, `sensor_baseline`, `current`, `decay`, `time`, `sensor_trend` in that order, each costing under 2 SE, and kept `counts recency sensor_change`. |
| Fold-fitted groups on top (`new_groups.csv`) | HMM regimes −0.0011 ± 0.0011 (not shown to help), stacked 3-gram +0.0021 ± 0.0012 (worse), both +0.0007 ± 0.0013. |
| Trims inside the kept groups (`trims.csv`) | Capping events-since at 50 costs nothing (+0.0001 ± 0.0008); dropping the last-50 or so-far count windows costs nothing either; dropping the last-5 (+0.0029) or last-20 (+0.0206) window hurts. |
| Fresh fold seed 2026 (`fresh_check.csv`) | The study's trimmed 3-group model vs D8: −0.0016 ± 0.0016, so the re-selection gain does not clearly reproduce. |

**The final comparison** (`python -m eventflow.stage3_report`, `results/stage3/final_comparison.csv`; each model retrained by `train.py` so its out-of-fold predictions are saved):

| model | Log Loss | vs D8 | vs tuned full set |
|---|---|---|---|
| GRU, no burn-in, 3-seed mean (D12) | **1.4265** | −0.0650 ± 0.0029 | −0.0560 ± 0.0027 |
| GRU, burn-in 30, 3-seed mean | 1.4307 | −0.0609 ± 0.0028 | −0.0518 ± 0.0027 |
| **gradient boosting, tuned, all 10 groups** | **1.4825** | **−0.0090 ± 0.0016** | |
| gradient boosting, tuned, re-selected 3 groups | 1.4873 | −0.0043 ± 0.0014 | +0.0048 ± 0.0015 |
| gradient boosting, D8 | 1.4916 | | +0.0090 ± 0.0016 |

What this says:
- **Tuning changed which features matter.** With half the features sampled per split, the trees spread their splits over more groups, and sensor and timing groups add a little each. That is the D8 caveat coming true.
- **Greedy elimination over-pruned.** Each removal looked harmless on its own (under 2 SE), but seven of them together cost 0.0048 ± 0.0015, more than 3 SE. Judged against the tuned full set, the 3-group model is worse. So the rule "remove whatever is not shown to help" is unsafe when many small groups are removed in a row; the Stage 3 study already applies a stricter combined check to its trims (together under 1 SE). Future selections should check the final set against the full set, not only each step.
- **Hidden regimes and n-gram stacking add nothing the history features don't already carry.** Recency and recent counts already locate the machine's regime, which matches EDA.md section 4 ("for gradient boosting, recency and recent-count features do the same job").
- **The gap between model families is far larger than any feature choice.** The GRU beats the best tree model by 0.056, about 20 paired SEs. Feature work on the trees moved the score by 0.009.

**Caveats.** The trims were tested on the re-selected set, not the full set. Tuning and selection used the same validation rows; the paired gaps above (5.6 and 3.2 SE) are large enough that the optimism this adds does not change the decision.

**Would change if:** a blend of the GRU and the tree model needs a different tree feature set (test it by blending), or the GRU is given the history features as extra inputs.

## D14. Preprocessing and features are frozen as `pipeline-v1`; baselines and models build on it

**Decision.** Stop preprocessing and feature work here, and score every baseline and model on one frozen setup, defined in code in `src/eventflow/pipeline.py`:

| part | frozen choice | from |
|---|---|---|
| validation | 5 folds by sequence, `test_like_plus` cut-offs | D1 |
| burn-in | 30 for tree, table, n-gram and linear models; none for sequence models | D2, D12 |
| cleaning | `Cleaner()` defaults: dead columns dropped, spikes to missing then clipped, causal forward-fill with masks, probe fusion, gap features | D3, D4, D5 |
| tree features | all ten `features.GROUPS`, 120,000 fit rows per fold | D13 |
| gradient boosting | learning rate 0.03, up to 1,000 iterations with early stopping, 31 leaves, 80 per leaf, L2 1.0, `max_features` 0.5 | D13 |
| deep inputs | `sequences.SequenceEncoder` channels | D12 |
| not used | HMM regimes, stacked 3-gram, trims, the D8 three-group selection, temperature scaling by default | D11, D13 |

`tests/test_frozen_pipeline.py` fails if `pipeline.py` drifts from the configs the evidence came from (`configs/stage3/hgb_tuned_full.yaml`, `configs/stage3/gru_burn_in_none.yaml`).

**Evidence.** Feature work has reached small returns: every Stage 3 change to the tree model moved it by at most 0.009 (D13), while the model family moved the score by 0.056 (GRU vs best tree model). The remaining gains are in models, blending and the rare classes, not in features.

**Status:** frozen on branch `stage3-hpc-experiments`. The configs that produced D8 and the earlier runs are unchanged, so every logged number stays reproducible.

**Would change if:** a baseline or model shows a clear, paired gain from a preprocessing or feature change. Then add `pipeline-v2` as a new entry; never edit v1 in place, so earlier scores remain comparable.

## D15. Two Stage 3 lines of work, merged: what agrees, and what `pipeline-v1` must change

**Context.** D9–D10 (all-rows feature audit) and D11–D14 (calibration, GRU cleaning, tuning on the sample, `pipeline-v1`) were done in parallel on two branches and merged together. Both started from D8, and the two numbering sequences were joined by renumbering the second one (its D9–D12 are now D11–D14, including in its code, configs and logged notes; its runs are 100–153 in `results/experiments.csv`).

**Where the two agree** (independent evidence, same folds and validation rows):

| question | all-rows audit (D9, D10) | Stage 3 study on 120,000 rows (D13) |
|---|---|---|
| HMM regimes as features | −0.0002 ± 0.0010 | −0.0011 ± 0.0011 |
| n-gram probabilities as features | −0.0001 ± 0.0011 (4-gram) | +0.0021 ± 0.0012 (3-gram) |
| more groups than D8's three | the ten groups beat the three by 0.0060 ± 0.0014 | the tuned ten beat the tuned three by 0.0048 ± 0.0015 |
| tuned settings | learning rate about 0.03, about half the features per split (D16, search on all rows) | learning rate 0.03, `max_features` 0.5 |

**Where they differ: training rows.** D13's tree scores (1.4825 for the tuned ten groups) are on a 120,000-row sample per fold. On all rows the untuned ten-group model already scores 1.4588, and D9 measured the gain from all rows directly: −0.0272 ± 0.0018 on identical rows. So `pipeline-v1`'s "120,000 fit rows per fold" for the tree model is superseded, and the tree-vs-GRU gap in D13 (0.056) overstates the real gap. Against the all-rows trees it is roughly 0.03 (1.4265 for the 3-seed GRU), to be measured paired once both are retrained on the merged code.

**Decision.** `pipeline-v2` (D14's rule: a new version, v1 stays reproducible) uses every training row for the tree model, with the D10 groups and the tuned settings that the all-rows confirmation (D16) supports. Its other choices are v1's: validation, cleaning, no burn-in for sequence models, no temperature scaling by default. D16 is now confirmed (`configs/hgb_stage3.yaml`); `pipeline.py` stays at v1 in code until v2 is written.

**Status:** proposed in the merge; agree in review.

## D16. Tune the gradient-boosting model with Optuna on the project's validation folds

**Method.** `python -m eventflow.tune` (`slurm/tune_hgb.sh`, two workers sharing one study) searches the five settings in `tune.STAGE2_SETTINGS` (`models/hgb.HGB_DEFAULTS` plus `max_features`): learning rate 0.03–0.2, leaves per tree 15–255, minimum rows per leaf 20–2,000, L2 regularisation 0.001–30, and the share of features each split may consider 0.2–1.0. It runs 60 trials of TPE sampling (the first 10 random), and the first trial is the Stage 2 settings. Each trial is scored exactly as `train.py` scores a config (`tests/test_tuning.py` checks this): the same five folds, all rows, and pooled out-of-fold Log Loss. A median pruner stops a clearly worse setting after its second fold.

**How the winner is judged.** The search picks its best trial on the same folds it reports, so that score is optimistic. `slurm/confirm_tuning.sh` re-scores the tuned and the Stage 2 settings with `train.py` on the tuning folds and on folds drawn with a fresh seed (`fold_seed: 2026`), each pair compared on identical rows. The tuned settings are adopted only if they also win on the fresh folds.

**Search result** (`results/tuning/hgb_stage2_trials.csv`, best setting in `hgb_stage2_best.json`). The search was stopped by hand after 32 finished trials (2 pruned): the best setting was found at trial 17 and none of the 14 trials after it came within 0.0001 of improving on it. Best: learning rate 0.033, 33 leaves, at least 246 rows per leaf, L2 9.7, `max_features` 0.52, scoring 1.4547 against 1.4595 for the Stage 2 settings (trial 0, which reproduces run 98 exactly). Trees per fold stayed at 584–840, under the 1,000 cap. The learning rate sits near the bottom of its range (0.03). The setting agrees with D13's independent search on the sample (learning rate 0.03, `max_features` 0.5).

**Confirmation** (runs 158–161, paired on identical rows, SE across the five folds):

| folds | Stage 2 settings | tuned settings | tuned − Stage 2 |
|---|---|---|---|
| the tuning folds | 1.4595 (run 158) | 1.4547 (run 160) | −0.0048 ± 0.0010, better in 5 of 5 folds |
| fresh folds (`fold_seed: 2026`) | 1.4607 (run 159) | 1.4565 (run 161) | −0.0043 ± 0.0009, better in 5 of 5 folds |

The gain holds on folds the search never saw and is barely smaller there, so it is not an artefact of choosing on the same folds.

**Decision.** Adopt the tuned settings: `configs/hgb_stage3.yaml` is the tuned classical model (the same model as run 160). The gain is small (0.3%), as expected when the Stage 2 settings were already reasonable; the lower learning rate with more, more strongly regularised trees and feature sampling at each split account for it.

**Would change if:** a later feature or data change moves the model enough that the search should be repeated (`python -m eventflow.tune --config <new config> --study <name>`).

**Note on the logged commands.** The search and the confirmation runs were launched before the merge of D15, when the tuned settings were passed as `params.hyper` and the fold seed as `seed`. The merged code calls them `params.hgb` and `fold_seed`, so their logged `code` fields show the old names.

## D17. A logistic regression on the same features as the simple classical model

**Why.** The brief asks for models spanning a range of complexity. A linear model on exactly the gradient-boosting model's inputs separates what the features carry from what the trees add by combining them. It also gives a direct comparison with the brief's template logistic regression (about 1.75 on the test set).

**Method.** `models/logreg.py`: categorical columns one-hot encoded; numeric columns mapped to a normal distribution by their training quantiles; missing values set to 0 with an indicator column each. Everything is fitted on training rows only. The model is multinomial with an L2 penalty and is fitted until it converges (up to 3,000 L-BFGS steps). `slurm/logreg.sh` sweeps C = 0.001, 0.01, 0.1, 1 on the eight D10 groups. On a 400-sequence sample, C = 0.01 did best, scoring 1.491 against 1.467 for the trees.

**Result** (all rows, the five tuning folds; runs 154–157). Every fit converged.

| C | 0.001 | 0.01 | 0.1 | 1 |
|---|---|---|---|---|
| Log Loss | 1.5283 | 1.5222 | **1.5201** | 1.5202 |

C = 0.1 and C = 1 are the same (paired difference +0.0000 ± 0.0001), so the sweep has reached its plateau. Against the tuned trees (run 160), the best logistic regression is worse by **0.0654 ± 0.0017**, in every fold.

**Decision.** Keep the logistic regression at C = 0.1 (`configs/logreg_stage2.yaml`) as the simple classical model. The two models read the same 195 columns, so the 0.065 gap is what the trees gain from combining features (interactions and thresholds), while the logistic regression's lead over the brief's template (about 1.75 on the test set) is mostly what the features carry.

**Would change if:** none expected; the model exists for the complexity comparison, not to be the submission.

## D18. The second deep model is a causal Transformer with ALiBi attention, trained exactly like the GRU

**Decision.** `models/transformer.py`: event, sequence-channel and static embeddings projected to 128 dimensions, then 3 pre-norm blocks with 4 attention heads and a feed-forward width of 256, under a causal mask (about 0.4M weights, similar to the GRU). Order is encoded with **ALiBi**: each head lowers its attention to an event k steps back by slope × k, so it starts out favouring recent events and learns from there. There is no learned position embedding. Training and scoring live in `models/sequence_training.py`, which reproduces the GRU's procedure exactly (`tests/test_transformer.py` checks identical predictions): the same inputs, the same inner early-stopping split, AdamW, gradient clipping, and the same seeds. Settings follow D12 for deep models: no burn-in and a calibration check. The learning rate is 1e-3 (the GRU uses 2e-3). The configuration is `configs/stage4/transformer.yaml`, run with 3 seeds by `slurm/sequence_model.sh`.

**Why these choices** (an 800-sequence sample, 3 folds; development checks, not logged runs):

| version | held-out result | what it showed |
|---|---|---|
| learned position embedding | 1.666 Log Loss, against 1.511 for the GRU | it memorised: training loss kept falling while held-out loss stalled at 1.71 |
| same, position embedding removed | held-out loss 1.64 after 25 epochs (GRU 1.57) | most of the memorising came from the 250 learned position vectors |
| ALiBi, `nn.TransformerEncoderLayer` | held-out loss 2.16 from the first epochs | a bug, not the model: PyTorch's inference fast path mishandles a per-head mask, so evaluation computed a different function from training (max difference 1.54 with dropout off) |
| **ALiBi, block written out (final)** | **1.542 Log Loss, +0.032 ± 0.008 against the GRU** | trains and evaluates consistently. `tests/test_transformer.py` now fails if training and evaluation modes ever disagree |

What this says: on small data a Transformer needs a bias towards recent events, which a GRU has built in. That matches the EDA's finding that useful memory fades with distance (EDA.md section 4). The remaining gap on 530 training sequences is expected to shrink with the full data, which is about 8 times larger.

**Full-data result** (all rows, the five tuning folds, 3 seeds each, both on the HPC GPU; runs 162–167 for the Transformer, 168–173 for the GRU, rerun with `configs/stage4/gru.yaml`). Paired on identical rows, SE across folds:

| comparison | difference | folds better |
|---|---|---|
| Transformer − GRU, seed by seed | +0.0236, +0.0217, +0.0191 (each ± 0.003–0.004) | 0 of 5 for every seed |
| Transformer − GRU, 3-seed averages (1.4489 vs 1.4265) | **+0.0224 ± 0.0025** | 0 of 5 |
| GRU 3-seed average − tuned trees (D16, 1.4547) | −0.0282 ± 0.0021 | 5 of 5 |
| Transformer 3-seed average − tuned trees | −0.0058 ± 0.0022 | 4 of 5 |

The GRU rerun on the GPU reproduces D12's 3-seed score exactly (1.4265), so the two lines of work agree. Temperature scaling changes neither model by more than 0.0002 (T between 0.995 and 1.022), confirming D11's finding that the deep models are already calibrated. Averaging seeds matters more for the Transformer (−0.011 against a single seed) than for the GRU.

Exploratory blends, with weights chosen on these same folds and so slightly optimistic: 0.8 GRU + 0.2 Transformer gains only −0.0009 ± 0.0007 over the GRU alone, while 0.8 GRU + 0.2 tuned trees gains −0.0029 ± 0.0005 (5 of 5 folds). The Transformer mostly repeats what the GRU knows; the trees add something different.

**Decision.** The GRU stays the main deep model. The Transformer is kept as the attention-based comparison: it beats the tuned trees but trails the GRU by 0.022 on the full data. The gap shrank from 0.032 on the sample, but not enough to close. The architectures were compared at near-default settings: the GRU's come from D12, and the Transformer's learning rate is the only one checked.

**Would change if:** a small Transformer sweep (learning rate, depth, dropout; about 3 minutes per seed on the GPU) closes most of the gap, or D12's burn-in comparison, which D12 asks for attention models, favours a burn-in. A blend of the GRU with the trees should be tested with weights chosen on held-out folds (the ensemble stage).

## D19. The GRU is re-established against the baselines, tuned to 256 units x 3 layers, and slimmed to four input groups

**Re-established comparison** (`configs/compare/`, `python -m eventflow.compare_models`, `results/compare/model_comparison.csv`). Every baseline and the GRU were re-run on the merged code with all training rows, `test_like_plus`, fold seed 2210: the same 19,500 validation rows, so every difference is paired. Tuned trees (D16 settings) 1.4560; Stage 2 trees 1.4595 (reproduces run 98); logistic regression (C = 0.01) 1.5222; 3-gram 1.6412. GRU 128x2, 3-seed mean: 1.4265 without burn-in (D12), 1.4307 with burn-in 30, which beats the tuned trees by 0.0294 +- 0.0024 and 0.0253 +- 0.0023. A single GRU (1.4381, SD 0.0018 over seeds) also beats them on every seed.

**Tuning** (`python -m eventflow.tune_gru`, `cluster/tune_gru.slurm`, study `results/tuning/tune_gru_no_burn_in`). Optuna (TPE, median pruner after 2 folds) over hidden size 64-256, 1-3 layers, dropout, learning rate, weight decay, embedding sizes and batch size; model seed 0; 80 trials (64 complete, 17 pruned). Trial 0, the old setting, reproduced 1.4362 exactly. Best (trial 75): 256 units, 3 layers, dropout 0.26, learning rate 7.0e-4, weight decay 2.6e-5, event embedding 32, input projection 32, batch 128, 1.4287; the eight best trials all agree on it.

**Confirmation and size** (3 seeds each, paired against the old GRU's 3-seed mean). Tuned 256x3: 1.4224, -0.0041 +- 0.0012 (single-seed mean 1.4310 vs 1.4381). Larger networks with the same settings are worse: 256x4 1.4243 (+0.0019 +- 0.0008 vs 256x3), 384x3 1.4252 (+0.0028 +- 0.0009), 512x3 1.4266. Allowing 80 instead of 40 epochs gave bit-identical results (every fold's best epoch was at or before 40).

**Decision.** The GRU setting is `configs/compare/gru_tuned_256x3_e40.yaml` (about 1.0 M parameters, no burn-in). It is the best model so far: 0.0336 +- 0.0025 better than the tuned trees. `models/gru.DEFAULTS` keeps the old values so earlier configs still reproduce.

**Input ablations** (`configs/gru/drop_*.yaml`, `python -m eventflow.gru_inputs`, `results/gru/input_ablation.csv`). The adopted GRU re-run without one input group at a time (`models/gru.INPUT_GROUPS`), 3 seeds each, paired against the base's 3-seed mean (1.4224); change = Log Loss without the group minus the base. Clearly needed: event codes +0.2570 +- 0.0050, timing +0.0161 +- 0.0014, sensors (both kinds) +0.0145 +- 0.0015, of which the robust-scaled levels alone +0.0047 +- 0.0009, severity +0.0016 +- 0.0005. No measurable value: missing/spike counts +0.0005 +- 0.0002, sensor z-scores +0.0002 +- 0.0007 (they duplicate the levels), position -0.0003 +- 0.0002. The static codes hurt: -0.0017 +- 0.0007 without them (1.4207). Dropping the static codes, and the z-score, count and position channels, is the next GRU candidate; it must be confirmed as one combined run, since the separate changes are not additive by construction.

**Slim GRU** (`configs/gru/{slim,fresh_*}.yaml`, `python -m eventflow.gru_slim`, `results/gru/slim_comparison.csv`). 3-seed means, each paired against the adopted GRU on identical rows. Project folds (seed 2210): without static codes 1.4207 (-0.0017 +- 0.0007), slim (without static codes, sensor z-scores, missing/spike counts and position) 1.4207 (-0.0017 +- 0.0008). Because both were chosen on these folds, they were re-scored on fresh folds (seed 2026), where the adopted GRU scores 1.4262: without static codes 1.4250 (-0.0011 +- 0.0007), slim 1.4248 (-0.0014 +- 0.0008). The gain is small, about 1.5-2 standard errors on each fold set, but it has the same sign and similar size on both. **Decision:** the GRU setting becomes `configs/gru/slim.yaml`: it scores at least as well as either alternative on both fold sets and uses four fewer input groups (event codes, timing, robust-scaled sensor levels and severity remain).

**Runs.** Logged as runs 174–239 (`compare/baselines`, `compare/gru`, `gru/inputs`, `gru/slim`). They were numbered 154–219 on the HPC and renumbered when this line of work was merged after D16–D18, as `cluster/merge_runs.py` does.

**How this fits with D16–D18** (written at the merge; the two lines of work ran in parallel from D15):

- *Trees.* The `compare/` tree score (1.4560) uses the D16 settings rounded to two or three digits (`configs/compare/hgb_tuned.yaml`); the confirmed model with the exact settings is run 160 (1.4547, `configs/hgb_stage3.yaml`). The gaps above are therefore about 0.001 larger than against the confirmed trees.
- *Logistic regression.* `configs/compare/logreg.yaml` uses C = 0.01 (1.5222), chosen on the sample before the full sweep. D17 settled on C = 0.1 (1.5201, `configs/logreg_stage2.yaml`).
- *Transformer.* D18 compared the Transformer against the old 128x2 GRU (1.4265). Against the slim GRU (1.4207) its gap is about 0.028, not 0.022, measured unpaired across the two logs; a paired comparison needs the slim GRU's out-of-fold predictions next to D18's. The Transformer has not been tuned, while the GRU now has.
- *Configs.* The GRU settings for later stages are `configs/gru/slim.yaml`. `configs/stage4/gru.yaml` stays as the D18 reference (the old GRU). The `drop` option lives in `models/gru.py` only; `models/transformer.py` does not support it.

**Would change if:** a tuned Transformer closes the gap, or a blend chosen on held-out folds beats the slim GRU alone.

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
| `features/data_size` | `python -m eventflow.train --config configs/hgb_{selected,full}_all_rows.yaml` |
| `features/all_rows_*` | `sbatch slurm/feature_audit.sh` (MBZUAI HPC) |
| `stage3/deep_cleaning` (12 GRU runs + their `+temperature` rows) | `python -m eventflow.train --config configs/stage3/gru_*.yaml --seed {0,1,2}` (on the HPC: `make hpc-stage3`) |
| `stage3/deep_cleaning_ensemble` | `python -m eventflow.deep_ablation` |
| `stage3/calibration` | `configs/stage3/ngram3_calibrated.yaml` and step 6 of `python -m eventflow.feature_followup` |
| `stage3/d8_reference`, `stage3/tuned_*`, `stage3/reselected`, `stage3/new_groups`, `stage3/trim`, `stage3/final`, `stage3/fresh_*` | `python -m eventflow.feature_followup` (`make hpc-followup`) |
| `stage3/hgb_final` | `python -m eventflow.train --config configs/stage3/hgb_{tuned_full,tuned_reselected,d8_reference}.yaml`, compared by `python -m eventflow.stage3_report` |
| `tuning/confirm` (runs 158–161; search trials in `results/tuning/`) | `sbatch slurm/tune_hgb.sh`, then `sbatch slurm/confirm_tuning.sh` |
| `models/logreg` (runs 154–157) | `sbatch slurm/logreg.sh` |
| `models/transformer`, `models/gru` | `sbatch -J <name> slurm/sequence_model.sh configs/stage4/<name>.yaml` (3 seeds each) |
| `compare/baselines`, `compare/gru` | `sbatch cluster/run_configs.slurm configs/compare/*.yaml[:seed]`, compared by `python -m eventflow.compare_models` |
| `gru/inputs` (tuning trials in `results/tuning/tune_gru_no_burn_in*`) | `sbatch cluster/tune_gru.slurm`; `sbatch cluster/run_configs.slurm configs/gru/drop_*.yaml:{0,1,2}`, compared by `python -m eventflow.gru_inputs` |
| `gru/slim` | `sbatch cluster/run_configs.slurm configs/gru/{slim,fresh_base,fresh_drop_static,fresh_slim}.yaml:{0,1,2}`, compared by `python -m eventflow.gru_slim` |
