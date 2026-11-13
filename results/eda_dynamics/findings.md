# EventFlow EDA: sequence dynamics findings (notebook 05)

## Event profiles

- Most repetitive: RECOVERY (repeats with p=0.74, mean run 3.7); strongest sensor responses: EMERGENCY_STOP → load_reading -1.11 SD; EMERGENCY_STOP → power_draw -0.92 SD; COMPONENT_REPLACED → vibration_fused -0.83 SD; EMERGENCY_STOP → temperature_fused -0.66 SD
  - Implication: Sensors move the way the event names say they should, so they work as readouts of the system's state; feed them as inputs alongside the event sequence.

## Memory

- Given the current event, the event 1 step back adds 0.098 nats, 10 steps back still 0.037; the gain halves by lag 6 and drops below 0.005 nats only around lag 40.
  - Implication: Useful memory spans tens of events, far beyond what a 3- or 4-gram sees. Sequence models should read at least the last ~40 events; hand-built features should summarise windows of 20-50 events.

## Bursts

- Every event is more likely right after itself (lift at 0-1 steps: 1.1× to 14.9×, largest for SENSOR_RESET); many then go quiet: 30-60 events later COOLING_FAULT runs at 0.16× its base rate and RECOVERY at 0.14×. MAINTENANCE_CHECK dips after itself and comes back after ~25-40 events (ratio 0.69 at 12 vs 1.56 at 30).
  - Implication: 'Events since X last happened' and 'share of X in the last 5/20 events' are the right hand-built features; a sequence model needs enough memory to see 30-60 steps back.

## Triggers

- Strongest cross-event triggers in a 5-event window: TEMP_WARNING → COOLING_ACTIVATED 4.0×; CONTROL_ALERT → SENSOR_RESET 3.5×; RECOVERY → ROUTINE_CHECK 3.3×; LOAD_INCREASE → LOAD_DECREASE 3.1×; LOAD_DECREASE → LOAD_INCREASE 2.5×. Strongest suppressions: COOLING_FAULT → RECOVERY 0.12×; COMPONENT_REPLACED → VIBRATION_WARNING 0.12×; RECOVERY → COOLING_FAULT 0.08×.
  - Implication: Events form families (thermal: TEMP_WARNING / COOLING_*; mechanical: VIBRATION / MAINTENANCE / COMPONENT_REPLACED; calm operation: RECOVERY, LOAD_*, ROUTINE_CHECK, SENSOR_RESET, CONTROL_ALERT, PRESSURE_WARNING), which points to hidden regimes (next section).

## Hidden regimes

- Held-out Log Loss falls from 2.180 (1 state) to 1.778 (3 states), 1.676 (8) and 1.658 (12); the 3-gram reaches 1.650. The 8 states read as named regimes, the largest being 'RECOVERY 0.86' (28% of the time, dwell 11 events) and 'COOLING_FAULT 0.67' (14%, dwell 14).
  - Implication: The stream behaves like a few persistent hidden regimes plus short-range grammar. A recurrent model's hidden state can play the role of 'which regime are we in'; an HMM with 8-12 states is also a legitimate, interpretable classical baseline.

## Systems

- One axis explains 67% of how sequences differ in event mix: RECOVERY (+0.69) against COOLING_FAULT (-0.57) and TEMP_WARNING (-0.39). COOLING_FAULT's share varies 16× more than chance, MAINTENANCE_CHECK's less than chance (0.7×, i.e. scheduled). Clusters do not match device_family or firmware (ARI ≤ 0.003). Mixing in a system's own transition counts does not help (best 1.7711 vs global 1.7741).
  - Implication: Systems share the same transition rules and differ in how much time they spend in the thermal-fault regime. So models should carry a running 'how fault-prone is this system so far' signal (e.g. share of COOLING_FAULT so far) rather than system-specific transition tables.

## Stability

- After the burn-in the mix is nearly stable: Cramér's V with position 0.030, and 0.015 from event 60 on. The residue sits in events 30-60 (COOLING_FAULT 12.9% vs 9.5% later, COMPONENT_REPLACED 6.6% vs 4.5%). Sensor trends with age are weak (|ρ| ≤ 0.11).
  - Implication: Test prefixes (90-220 events) sit in the stable part, so one model for all positions is fine; position can stay a weak input. If the burn-in ablation is run, also try a cutoff at 60.

## Time

- The (current, next) event pair explains only 2.6% of the variation in the log gap; every class has the same gap shape (CV 0.72-0.77, gamma shape ≈ 1.9, so arrivals are more regular than a Poisson process).
  - Implication: For prediction, time features add little (consistent with the quick ablation in notebook 03). For generation, gaps can be sampled from one shared distribution (clipped to [0.05, 7.5]) without hurting realism much.

## Sensors

- The 8 informative sensors need 6 components for 90% of their variance (little redundancy after probe fusion). The inferred regime explains up to 27% of a sensor's variance (vibration_fused), more than the current event does for 8 of 8 sensors.
  - Implication: Sensors carry information about the regime beyond the current event label; they are most useful as smoothed, recent-history inputs (rolling means, z-scores).

## Rare classes

- Together the four rare classes are 4.5% of next events but 11% of the 3-gram's Log Loss. Their best single signals are weak (lift 2.2-3.2×, from recent calm-operation events), except SENSOR_RESET, which bursts (lift 8.1× after a recent SENSOR_RESET). No sensor appears among the top signals.
  - Implication: Expect a hard floor on Log Loss from these classes: the realistic goal is calibrated small probabilities, never confident predictions. Temperature scaling matters most here.

## Generation

- Over the 30 unseen events, the i.i.d. sampler falls outside the real 95% interval on 6 of 8 long-range statistics; the 3-gram sampler on 4 (distinct events (mean), RECOVERY count (var), COOLING_FAULT count (var), steps to first COOLING_FAULT (mean)); an independent real set on 1.
  - Implication: Report these long-range statistics next to bigram/trigram JS in the generative study. Burst and episode statistics (count variance, longest run, time to first fault) are where a model with longer memory should beat the n-gram.

