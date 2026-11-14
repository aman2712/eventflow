# EventFlow: Is the EDA actually right?

AI2210 Group Project · companion to `EDA.md` · evidence in `notebooks/06_eda_validity_checks.ipynb`, numbers in `results/validity/`

Notebooks 02 to 05 produced a long list of findings. Before anyone builds a model on them, it's worth asking a blunt question: which of these would survive someone actively trying to break them? A pattern in pooled data can come from something other than what we think it does. The classic trap in this dataset is mixing systems. If some systems are just more fault-prone than others, pooling them makes faults look bursty and makes long fault-free stretches look like recovery periods, even if the order of events inside every system were random.

So notebook 06 gives every important claim a **null**: a version of the data that keeps everything except the thing the claim is about. If the effect is still there against the null, the claim stands. If not, it gets revised or dropped, and `EDA.md` now carries the corrected version. Test labels are never touched.

**Scorecard: 15 claims tested · 8 confirmed (3 with smaller magnitudes or a caveat) · 6 revised · 1 refuted.** The full register with every number is `results/validity/claims_register.csv`.

---

## 1. Is the data we used the data we were given?

Yes. The training file came as five parts because of an upload limit, and the stitched file was checked cell by cell against them: same 1,203,963 rows, identical categorical cells and missing-value pattern, and a largest numeric difference of 9e-16, which is just float re-serialisation. The two copies of the test file are byte-identical. SHA-256 checksums of the three files every notebook reads are in `results/validity/data_checksums.csv`, so any teammate can confirm they're on identical data.

Six of the brief's seven factual statements about the data hold exactly (6,500 training and 900 test sequences, chronological order, one label per test history with matching ids, 14 classes, prefixes that end right before the target). The one deviation: the brief says test prefixes run 90 to 250 events, and they actually run 90 to 220. That 250 is the longest *full* training history, and test prefixes behave exactly like full histories cut 30 events before the end. So the deviation is itself evidence for how the test was built, which is the cut our validation copies (D1).

## 2. Does our validation measure the same thing as the test?

Rebuilding the brief's two reference baselines on our test-like validation, without the test labels:

| baseline | our validation | brief (test, approx.) |
|---|---|---|
| uniform | 2.639 | 2.64 |
| previous-event transition table | 1.759 | 1.81 |
| template-style logistic regression | 1.702 | 1.75 |

Same ordering, and the gap between the two baselines is 0.057 here against about 0.06 in the brief. Both of ours sit about 0.05 lower, roughly one standard error of a 900-row score (0.040). So the pipeline is sound, and the practical takeaway is to expect the final test score to land up to ~0.05 above validation. Comparisons between models should lean on validation differences, which share that offset.

## 3. Assumptions register

Every assumption the EDA or the pipeline leans on, how it was tested, and where it stands. "Outlined" means it can't be tested without breaking a rule, so it's stated openly instead.

| # | assumption | how it was tested | result | status |
|---|---|---|---|---|
| A1 | The stitched training file equals the uploaded parts | cell-by-cell comparison, checksums | identical up to 9e-16 float noise | ✅ confirmed |
| A2 | The test prefixes are full sequences cut 30 events before the end | length endpoints, KS test, adversarial classifier (02, 03, 04) | both endpoints shift by exactly 30, KS p = 0.78, AUC 0.487 | ✅ confirmed |
| A3 | Test systems come from the same population as training systems | adversarial validation on inputs only (04) | a classifier can't tell them apart at the L − 30 cut | ✅ confirmed |
| A4 | Our validation reproduces test-level scores | rebuilt the brief's baselines (06 §10) | same ordering and gap; ~0.05 lower, about 1 SE | ✅ confirmed, with a known offset |
| A5 | The start-up regime lasts 30 events | changepoint plus a 200-sample bootstrap over systems (06 §4) | fades out around event 65 (95% interval 45 to 70) | 🔄 revised: 30 stays the default cut, 60 becomes a required ablation (D2) |
| A6 | After start-up the stream is close to stationary | position vs next-event mix (05 §7) | Cramér's V 0.030, 0.015 from event 60 on | ✅ confirmed, consistent with A5 |
| A7 | Spikes are glitches, and 6σ is a sensible threshold | diagnostics repeated at 4, 5, 6, 8, 10σ (06 §8) | isolated and single-sensor from 6σ up; lower thresholds catch real multi-row excursions | ✅ confirmed above ~6σ |
| A8 | Missing values are random and short | run lengths and dependence on events (02 §2) | independent drops, runs of at most 4 rows | ✅ confirmed (audit) |
| A9 | Telemetry channels, `operator_group` and `shift_code` carry no signal | η², lookup tables, then a non-linear model and sequence-level correlations (06 §7) | adding them makes held-out Log Loss worse (+0.012, +0.006); \|ρ\| ≤ 0.013 | ✅ confirmed |
| A10 | Features and cleaning are causal and fitted on training folds only | unit tests that delete the future and compare outputs | 11 tests pass | ✅ confirmed |
| A11 | Validation folds don't leak systems | folds split by `sequence_id` | disjoint by construction, checked in tests | ✅ confirmed |
| A12 | Bursts, triggers and suppressions are order effects | within-sequence shuffle null (06 §2) | all survive; raw lifts overstate them | ✅ confirmed, smaller |
| A13 | Long quiet periods after an event are a time effect | shuffle null at 10, 30, 60 events (06 §2) | real for ~10 to 40 events; at 60 the real and shuffled lifts are equal | 🔄 revised |
| A14 | Systems differ a lot in their event mix | overdispersion vs one shared HMM; split-half reliability (06 §3) | identical simulated systems already reproduce most of the spread; a modest real system effect remains | ❌ refuted as stated, 🔄 replaced by "modest real differences" |
| A15 | Memory ends around 40 events back | bootstrap over sequences, three splits (06 §5) | most memory is in the last ~20 events; a small tail stays above zero at 65 | 🔄 revised |
| A16 | There are ~8 nameable hidden regimes | 8-state HMM refit on four subsets with different seeds (06 §6) | 4 states reproduce every time, 1 mostly, 3 don't | 🔄 revised |
| A17 | Time runs on one shared clock | gap variance explained by events, context, sensors, system (06 §9) | events and sensors explain ≤ 2.6%; the system explains 6.7%, about 10× chance | 🔄 revised: each system has its own pace |
| A18 | The test labels have the same class mix as validation | can't be tested without using test labels for a decision | outlined only; label mix printed once as description in 02/03 | 📝 outlined |
| A19 | The brief's benchmark numbers were computed on this exact test file | can't be verified from our side | consistent with A4 | 📝 outlined |

## 4. What changed in `EDA.md`

- **Burn-in.** "The first 30 events are a start-up regime" became "a start-up regime that fades out over the first ~65 events". D2 updated.
- **Quiet periods.** The long refractory periods (COOLING_FAULT at 0.16× its rate 30 to 60 events later) were mostly system mix. What's real is a quiet stretch of roughly 10 to 40 events after a burst.
- **System differences.** "COOLING_FAULT varies 16× more than chance" was the wrong comparison, since regimes alone produce 14×. Replaced by the split-half result: systems differ for real, mostly in thermal and vibration propensity, and modestly.
- **Memory.** "Drops below 0.005 nats around 40" became "most of it within ~20 events, with a small tail past 65".
- **Regimes.** The 8-state table now says which states are reproducible.
- **Time.** "One shared clock" became "independent of events, with a per-system pace".
- **Benchmarks.** Added the baseline sanity check and the expected ~0.05 offset to test.

## 5. The insights that survived

So what do we actually know, with the weak claims stripped out?

1. **Order matters a lot over the last ~20 events.** Bursts, triggers and suppressions all beat the shuffle null by wide margins (TEMP_WARNING → COOLING_ACTIVATED 4.0× against 1.1× shuffled; COOLING_FAULT → RECOVERY 0.12× against 0.70×). That's the strongest, most model-relevant signal in the data, and it's what separates history models (1.484) from current-row models (1.718).
2. **The stream behaves like persistent regimes.** The HMM Log Loss curve and the fact that a shared regime model reproduces most of the between-system spread both say the same thing. Four regimes are solid enough to name: cooling-fault episodes, thermal build-up, mechanical warning and repair.
3. **Systems differ, a bit, and in a specific way.** Thermal and vibration propensity carry over from a system's first half to its second (ρ ≈ 0.3) even 40+ events apart. That's the case for slowly updated "share so far" features, with a small expected gain.
4. **Start-up is a fading transient.** Training from position 30 keeps some of it, which is cheap to test with a 60 cut.
5. **Time is a per-system pace.** It's unrelated to what's happening, so it's low priority for prediction. For the generator, though, one pace per sequence plus gaps around it should match real timing better than one shared distribution.
6. **The cleaning decisions hold.** Dead columns are dead under a non-linear model too, and the 6σ spike threshold sits right where glitches stop and real excursions start.
7. **Validation is trustworthy, with a known offset.** It ranks models like the test does; absolute scores will look about 0.05 better than the test.

## 6. Is the EDA complete against the brief?

| brief asks | where it's covered | status |
|---|---|---|
| §5.1 event classes | class mix, rare classes, per-class signal (03; 05 §8) | ✅ |
| §5.1 sequence lengths | length distributions, the L − 30 test construction (02 §1; 03) | ✅ |
| §5.1 measurements | quality, dead columns, sensor responses, representations (02 §2–3; 03; 05 §7; 06 §7–8) | ✅ |
| §5.1 missing values | rates, runs, randomness, handling (02 §2; D5) | ✅ |
| §5.1 temporal structure | burn-in, memory, bursts, triggers, regimes, stationarity, time gaps, all stress-tested (05; 06) | ✅ |
| §5.2 validation that reflects the task and uses no future information | adversarial study, scheme comparison, benchmark check (04; 06 §10; D1; D7) | ✅ |
| §4.1 evidence for which representations should help | representation gains and quick ablation (03), memory and recency findings (05; 06) | ✅ (the model-side ablations come later) |
| §4.3 experiment record | `results/experiments.csv`, 56 rows so far | ✅ ongoing |
| §4.4 reference statistics for judging generated sequences | marginal, ordering and long-range statistics with noise floors (03; 05 §10), plus the per-system pace (06 §9) | ✅ ready for the generative study |

What's still open is model work, which the EDA has set up: the burn-in ablation (30 vs 60), the feature-group ablations from D3, and the generative study itself.

## Reproduce

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/06_eda_validity_checks.ipynb   # ~4 min
```

Outputs: `results/validity/*.csv` (claims register, checksums, every null comparison) and `results/figures/validity_*.png`.
