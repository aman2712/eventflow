# EventFlow EDA findings

## Schema

- 16 continuous sensor columns, 4 string categoricals, 2 small integer codes (severity, shift_code); static per sequence: device_family, firmware_channel.
  - Implication: Static columns describe the system and belong in a sequence-level embedding; the rest change event to event.

## Integrity

- No duplicate keys, no time reversals, no train/test ID overlap, index steps are contiguous.
  - Implication: Rows can be treated as clean chronological sequences; no repair step needed.

## Lengths

- Train sequences are 120-250 events (mean 185); test prefixes are 90-220 (mean 154). Both endpoints shift by exactly 30, and train lengths minus 30 are statistically indistinguishable from test prefix lengths (KS p=0.78).
  - Implication: Strong evidence the test histories were cut 30 events before the end of full-length sequences. The default validation cutoff should therefore be prefix = L - 30 on held-out training sequences, and checked against random cutoffs below.
- Next-event mix at train cut L-30 vs test labels: JS=0.0015; mid-window positions: JS=0.0011; all positions: JS=0.0029.
  - Implication: The smaller the JS at the hypothesised cut relative to the others, the more confident we can be in the cut rule. Either way, score validation at one test-like cutoff per held-out sequence.

## Target

- Uniform Log Loss = 2.639; training-prior Log Loss on the test labels = 2.171. Most common next event: RECOVERY (26.6%); classes under 2%: CONTROL_ALERT, PRESSURE_WARNING, ROUTINE_CHECK, SENSOR_RESET.
  - Implication: Rare classes dominate Log Loss when the model is overconfident about them, so probability calibration and label smoothing / temperature scaling are worth testing.

## Event history

- Order-1 (current event only) val Log Loss 1.771; best n-gram is order 4 at 1.641 (window) / 1.676 (cut, n=1300), a gain of 0.130 nats from longer event context.
  - Implication: This n-gram is a legitimate classical baseline in its own right, and its curve tells us how much a sequence model can gain from event identity alone before sensors and time are added.
- Most predictable current event: RECOVERY (next = RECOVERY with p=0.73); least predictable: ROUTINE_CHECK (row entropy 2.46 nats).
  - Implication: Error analysis later should be broken down by current event; the high-entropy rows are where extra context has to earn its keep.

## Time

- Best single time feature: 'mean_gap_last10' (+0.0081 nats over current event alone); position adds -0.0007, elapsed time 0.0001.
  - Implication: Feed log-gaps and local rate features to every model; for the sequence models, the log gap is a natural extra input channel next to the event embedding.

## Categoricals

- Fully determined by event_type (redundant): subsystem. Largest gain over current event: severity (+0.0054 nats); smallest: operator_group (-0.0005).
  - Implication: Drop pure relabellings of event_type from the deep models (they just duplicate the event embedding); keep the columns with a clear positive gain and test the near-zero ones in an ablation.

## Sensors

- 1.18% of rows contain at least one extreme value (|robust z|>6); 13.9% of spiking rows have a spiking neighbour; a spike indicator adds -0.0001 nats over the current event.
  - Implication: Isolated spikes look like glitches: clip or winsorise using training-split quantiles (and keep an is_spike flag if it carries signal) so the neural models are not dominated by a few huge inputs.
- 19.52% of rows have at least one missing sensor; median missing-run length 1 row(s); missing-count indicator adds -0.0002 nats over the current event; average per-sensor missing rate ranges 1.29%-1.42% across current events.
  - Implication: Use forward-fill of the last valid reading (causal) plus missing indicators; for the deep models feed a mask channel. Fit any imputation statistics on the training split only.
- Strongly correlated sensor pairs (|rho|>0.8): vibration_reading~vibration_probe_b (0.81).
  - Implication: Redundant probes can be averaged, or turned into a 'disagreement' feature (|a-b|), which may flag a faulty probe.
- Most informative sensors: vibration_reading, coolant_flow, vibration_probe_b, efficiency_estimate. On average the best representation is 'rolling mean last 5' (mean gain 0.0092) vs raw 0.0087. Sensors with essentially no signal (best gain < 0.002): telemetry_ch_3, telemetry_ch_4, ambient_index, telemetry_ch_1, telemetry_ch_2.
  - Implication: Give models both level and change/normalised views of the strong sensors, and run an ablation that drops the weak ones; if they don't help they are pure noise inputs for the neural nets.

## History features

- Top single feature: since_RECO (+0.0732); strongest group by max gain: recency.
  - Implication: These are univariate gains on top of the current event, so they overlap; the group ablation below shows what survives jointly.
- Quick HGB goes from 1.717 (current row only) to 1.490 (all groups) on the validation window; biggest single step: 'B: + previous 4 events' (-0.115).
  - Implication: This is the shape of the evidence the report needs. In the modelling phase redo it as leave-one-group-out from the final model and over several validation folds.

## Error analysis (quick model)

- Largest shares of validation loss come from true next events MAINTENANCE_CHECK, TEMP_WARNING, VIBRATION_WARNING; calibration gap (mean confidence minus accuracy) across confidence quintiles ranges -0.009 to +0.013.
  - Implication: If the gap is consistently one-signed, a post-hoc temperature scaling fitted on validation predictions is a cheap Log Loss win.

## Train vs test

- 0 of 23 columns differ between train rows at L-30 and test last rows at p<0.01 (largest: temp_probe_b, stat=0.048, p=0.0522).
  - Implication: No meaningful shift means a validation built at the L-30 cut on training sequences should track test Log Loss closely.

## Generative setup

- Reference: 300 held-out prefixes x 5 samples x 20 steps. Bigram JS vs real: unigram sampler 0.1065, 4-gram sampler 0.0070, independent-real noise floor 0.0075; trigram JS 0.259 / 0.063 / 0.064.
  - Implication: The bigram/trigram JS separates the order-blind sampler from the n-gram, so it is a valid order-sensitive diagnostic. A generator is as good as the data allows when its JS values reach the noise floor; report every diagnostic next to it.

