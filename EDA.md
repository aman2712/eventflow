# EventFlow: Exploratory Data Analysis

AI2210 Group Project · one entry point for the five EDA notebooks · every number here is printed by a notebook and saved under `results/`

So what does this dataset actually look like, once you stop treating it as a table and start treating it as 6,500 systems living through time? This document tells that story in order, from "is the data sound" to "how does the event stream behave" to "what does that mean for the models". Each section says which notebook holds the evidence, and the figures live in `results/figures/`.

| notebook | what it answers | outputs |
|---|---|---|
| `01_eda.ipynb` | the data at a glance (Aman) | inline |
| `02_data_audit.ipynb` | what is broken, suspicious or misleading | `results/audit/`, `AUDIT.md` |
| `03_eda_deep_dive.ipynb` | how the test was built, which columns and representations carry signal | `results/eda/` |
| `04_validation_design.ipynb` | which validation scheme to select models on | `results/validation_design/`, `DECISIONS.md` D1 |
| `05_eda_sequence_dynamics.ipynb` | how the event stream behaves over time | `results/eda_dynamics/` |

Ground rules throughout: the test **labels** are never used to make a decision (the audit and notebook 03 only print their mix next to training mixes, as description); statistics are fitted on training sequences and checked on held-out ones; next-event targets come from positions ≥ 30 unless a section says otherwise.

---

## 1. The data at a glance

- 6,500 training sequences (1,203,963 events, 120 to 250 events each, mean 185) and 900 test prefixes (138,828 events, 90 to 220 each, mean 154). Each sequence is one system's history.
- 14 event classes, 16 continuous sensor columns, 4 string categoricals and 2 small integer codes. `device_family` and `firmware_channel` never change inside a sequence; everything else changes event to event.
- The structure is clean: no duplicate keys, no time reversals, contiguous indices, no overlap between train and test (`02`, section 1b).

## 2. Data quality

Full detail and the Go / No-Go verdict are in `AUDIT.md`. The short version:

- **Glitch spikes** in 1.18% of rows, one sensor at a time, at the same rate whatever the event, so they behave like pipeline errors. They push `pressure_reading` and `control_signal` to excess kurtosis of about 17. Treated as missing (`DECISIONS.md` D4). Figure: `audit_02_spike_example.png`.
- **Missing values** in 19.5% of rows (about 1.3 to 1.6% per sensor), dropping independently in runs of at most 4 rows. Never drop rows; forward-fill with masks (D5).
- **Dead columns**: `telemetry_ch_1` to `_4` explain less than 0.001 of the variance of the current and the next event. `subsystem` is a relabelling of `event_type`. `operator_group` is uniform to four decimals. All excluded (D3). Figure: `audit_03_sensor_signal_eta2.png`.
- **"Impossible" negatives** in `coolant_flow` and `efficiency_estimate` are signal: negative coolant flow shows up in 45.9% of COOLING_FAULT rows and 2.6% of ROUTINE_CHECK rows. Kept as they are. Figure: `audit_01_impossible_values_by_event.png`.

## 3. The target, and how the test was built

- RECOVERY is the most common next event (26.6%); four classes sit under 2% (CONTROL_ALERT, ROUTINE_CHECK, PRESSURE_WARNING, SENSOR_RESET). The uniform Log Loss is 2.639 and always predicting the training prior gives about 2.17.
- **The first 30 events of every sequence are a start-up regime.** RECOVERY is 8.6% of next events there and 30.2% afterwards, and that stretch is 16% of all training transitions. Every test prefix is at least 90 events long, so the test never asks about it (`02`, section 4a; D2). Figure: `audit_04_burn_in_regime.png`.
- **The test was built by cutting each full sequence 30 events before its end.** Both endpoints of the length range shift by exactly 30 and the distributions match (KS p = 0.78). A classifier cannot tell L − 30 prediction points apart from the real test prediction points (adversarial AUC 0.487), while the template's all-transitions split is easy to tell apart (0.763) and is pessimistic by about 0.08 nats for every model (`04`; D1). Figure: `valdesign_adversarial_auc.png`.

## 4. How the event stream behaves (`05`)

**Memory reaches back tens of events.** Given the current event, the event 1 step back still adds 0.098 nats of information about the next event, 10 steps back 0.037, and the gain only drops below 0.005 nats around 40 events back. A 3- or 4-gram sees a small slice of that. Figure: `eda5_02_memory_decay.png`.

**Events come in bursts, then go quiet.** Every event is more likely right after itself, from 1.1× up to 14.9× (SENSOR_RESET). Many then fall well below their usual rate: 30 to 60 events after the last occurrence, COOLING_FAULT runs at 0.16× its base rate and RECOVERY at 0.14×. Two events show a rhythm. MAINTENANCE_CHECK dips after itself (0.69× at 12 events) and comes back around 25 to 40 events later (1.56× at 30). LOAD_INCREASE dips to 0.60× at 30 and rises to 1.41× around 50. Figure: `eda5_03_hazard_since_last.png`.

**Events trigger each other in families.** Within a 5-event window: TEMP_WARNING makes COOLING_ACTIVATED 4.0× more likely, CONTROL_ALERT makes SENSOR_RESET 3.5× more likely, RECOVERY makes ROUTINE_CHECK 3.3× more likely, and LOAD_INCREASE and LOAD_DECREASE follow each other (3.1× and 2.5×). The strongest suppressions make sense too: a recent COOLING_FAULT makes RECOVERY 0.12× as likely, a recent COMPONENT_REPLACED does the same to VIBRATION_WARNING (0.12×), and a recent RECOVERY makes COOLING_FAULT 0.08× as likely. Three families stand out: thermal (TEMP_WARNING, COOLING_ACTIVATED, COOLING_FAULT), mechanical (VIBRATION_WARNING, MAINTENANCE_CHECK, COMPONENT_REPLACED, EMERGENCY_STOP) and calm operation (RECOVERY, the LOAD events, ROUTINE_CHECK, SENSOR_RESET, CONTROL_ALERT, PRESSURE_WARNING). Figure: `eda5_04_trigger_lift.png`.

**There are hidden operating regimes.** A hidden Markov model fitted on training sequences cuts held-out next-event Log Loss from 2.180 (1 state) to 1.778 (3 states), 1.676 (8) and 1.658 (12), close to the 3-gram's 1.650 on the same rows. The 8 states read like named regimes:

| regime (8-state HMM) | time spent | typical stay | what it emits |
|---|---|---|---|
| healthy / recovered | 28% | 11 events | RECOVERY 0.86 |
| cooling-fault episode | 14% | 14 events | COOLING_FAULT 0.67, MAINTENANCE_CHECK 0.16 |
| mechanical warning | 13% | 6 events | VIBRATION_WARNING 0.44, MAINTENANCE_CHECK 0.20 |
| thermal build-up | 13% | 5 events | TEMP_WARNING 0.60, COOLING_ACTIVATED 0.15 |
| normal operation | 11% | 6 events | RECOVERY 0.42, LOAD_INCREASE 0.11 |
| repair | 8% | 3 events | COMPONENT_REPLACED 0.33, MAINTENANCE_CHECK 0.30 |
| emergency handling | 8% | 3 events | MAINTENANCE_CHECK 0.31, EMERGENCY_STOP 0.29, VIBRATION_WARNING 0.25 |
| load / sensor housekeeping | 6% | 6 events | LOAD_INCREASE 0.16, SENSOR_RESET 0.14 |

Figures: `eda5_05_hmm_states_curve.png`, `eda5_05_hmm8_emissions.png`.

## 5. How systems differ, and whether they drift (`05`, `02`)

- **One axis explains 67% of how systems differ in their event mix**: RECOVERY against COOLING_FAULT and TEMP_WARNING. COOLING_FAULT's share varies 16× more across systems than chance would produce, RECOVERY's 9.7×; MAINTENANCE_CHECK varies *less* than chance (0.7×), which fits a schedule. Figure: `eda5_06_system_heterogeneity.png`.
- **The metadata doesn't explain it.** Clusters of systems match neither `device_family` nor `firmware_channel` (adjusted Rand index ≤ 0.003), and those columns add under 0.001 nats on top of the current event (`02`, 3b).
- **Systems share the same rules.** Mixing a system's own transition counts into the global transition table doesn't help (1.7711 against 1.7741 for the global table alone, a gain of 0.003 nats at best). So systems differ in how long they sit in the thermal-fault regime, and they all follow the same transitions while they're there.
- **After start-up the stream is close to stationary.** Position explains almost nothing of the next-event mix (Cramér's V 0.030, and 0.015 from event 60 on). What remains sits in events 30 to 60, where COOLING_FAULT is still a little high (12.9% against 9.5% later). Sensor levels drift slowly with age (|ρ| ≤ 0.11). Figure: `eda5_07_post_burn_in_stability.png`.

## 6. Time (`05`, `03`, `02`)

- Inter-event gaps are clipped to exactly [0.05, 7.5], with small pile-ups on both bounds (`audit_02_gap_clipping.png`).
- **Time behaves like a separate clock.** The (current, next) event pair explains only 2.6% of the variation in the gap before the next event, and every class has the same gap shape (coefficient of variation 0.72 to 0.77; gamma shape about 1.9, so arrivals are more regular than a Poisson process). Figure: `eda5_08_time_as_clock.png`.
- So the best single time feature adds only 0.008 nats on top of the current event (`03`), and in the quick gradient-boosting ablation time features add nothing once event history is in.

## 7. Sensors (`03`, `05`)

- **Sensors react to events the way their names suggest.** EMERGENCY_STOP cuts load by 1.11 standard deviations and power by 0.92; COMPONENT_REPLACED drops vibration by 0.83; COOLING_FAULT drops coolant flow by 0.42; TEMP_WARNING raises temperature by 0.36 and VIBRATION_WARNING raises vibration by 0.37. Figure: `eda5_01_sensor_fingerprint.png`.
- **They read out the hidden regime.** The inferred HMM regime explains up to 27% of a sensor's variance (fused vibration), more than the current event does, for all 8 informative sensors.
- The informative ones are vibration, coolant flow, efficiency, temperature, control signal, power, load and pressure. They need 6 components for 90% of their variance, so there is little redundancy once the two probe pairs are fused. The best representation is usually a short rolling mean (`03`, `eda_08_sensor_representation_gain.png`).

## 8. The rare classes (`05`)

- CONTROL_ALERT, ROUTINE_CHECK, PRESSURE_WARNING and SENSOR_RESET are 4.5% of next events but 11% of the 3-gram's Log Loss.
- Three of them carry almost no signal: their best single feature lifts them only 2.2 to 3.2×, always from recent calm-operation events, and they essentially never make the 3-gram's top three predictions. SENSOR_RESET is the exception, since it bursts (8.1× more likely right after another one). No sensor shows up among their top signals.
- So expect a floor on Log Loss from these classes: the realistic target is small, well-calibrated probabilities.

## 9. What to expect from models (`03`, `04`, `05`)

Pooled 5-fold validation at the L − 30 cut, with burn-in targets excluded from fitting (`results/validation_design/scheme_summary.csv`):

| model | Log Loss |
|---|---|
| training prior | ≈ 2.17 |
| current event only (1-gram) | 1.767 |
| best n-gram (order 3) | 1.641 |
| HMM, 12 states (single split, all post-burn-in rows) | 1.658 (vs 1.650 for the 3-gram on the same rows) |
| gradient boosting, current row | 1.718 |
| gradient boosting, full history features | **1.484** |

The history features that matter most are recency ("events since X last happened", with since-RECOVERY the strongest single feature at +0.073 nats) and recent counts. That matches the memory, burst and regime findings above.

## 10. Reference statistics for the generative study (`03`, `05`)

- Short-range statistics can't separate a decent model from an n-gram: a plain 4-gram sampler already matches real data on bigram and trigram JS (0.0070 against a 0.0075 noise floor).
- Over the 30 events a test-like prefix never sees, longer-range statistics do separate them. The i.i.d. sampler falls outside the real 95% interval on 6 of 8 statistics and the 3-gram sampler on 4: it over-disperses the RECOVERY count (variance 55.4 against 46.2), under-disperses the COOLING_FAULT count (18.1 against 23.1), reaches the first COOLING_FAULT too early (19.1 steps against 20.6), and visits slightly too many distinct events. An independent set of real continuations falls outside on 1 of 8, which shows the intervals are tight but fair. Table: `results/eda_dynamics/generative_longrange_reference.csv`.

---

## What this means for the models

Pulled together, these are the representation choices the EDA supports. Each one points at its evidence above.

1. **Read long histories.** Memory matters out to about 40 events back (section 4), so a sequence model should see at least the last 40 to 64 events. Hand-built features should summarise windows of 20 to 50 events.
2. **Give the model a sense of regime.** The stream behaves like persistent hidden regimes (section 4). A recurrent model's hidden state can carry that; for gradient boosting, recency and recent-count features do the same job, and an 8 to 12 state HMM is a sensible, interpretable classical baseline.
3. **Track how fault-prone the system is so far.** Systems differ in regime occupancy, and their own transition tables don't help (section 5). Running shares such as "share of COOLING_FAULT so far" are the right per-system signal.
4. **Use sensors as smoothed state readouts.** Rolling means of the 8 informative sensors, with masks for missing values, and nothing from the dead columns (sections 2 and 7).
5. **Keep time simple.** A log gap and a local rate are enough for prediction; generation can sample gaps from one shared, clipped distribution (section 6).
6. **Train after the burn-in, validate where the test lives.** Targets from position 30 on (try 60 as an ablation), validation at L − 30 plus random cutoffs in 90 to 220 (sections 3 and 5; D1, D2).
7. **Calibrate.** The rare classes set a floor on Log Loss and the quick model's confidence was already nearly calibrated, so temperature scaling is the cheap last step (section 8).

## Reproduce

```bash
make setup                                   # or: pip install -r requirements.txt
python -m pytest tests -q
jupyter nbconvert --to notebook --execute --inplace notebooks/02_data_audit.ipynb          # ~2 min
jupyter nbconvert --to notebook --execute --inplace notebooks/03_eda_deep_dive.ipynb       # ~8 min
python -m eventflow.validation_study                                                       # ~10 min
jupyter nbconvert --to notebook --execute --inplace notebooks/04_validation_design.ipynb   # seconds
jupyter nbconvert --to notebook --execute --inplace notebooks/05_eda_sequence_dynamics.ipynb  # ~7 min
```
