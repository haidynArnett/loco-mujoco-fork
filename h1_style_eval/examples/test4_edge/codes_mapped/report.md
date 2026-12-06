# Evaluation report

Analysis window: drop the first 2 s and the 0.5 s before a fall; fall = first of non-finite qpos, a root quaternion with norm outside 1 +- 0.1, absorbing, alive False, pelvis tilt > 30 deg; walking success = no fall and >= 5 strides; stomp threshold 0.5. Values: pooled over seeds, [95% cluster-bootstrap CI over episodes, B = 1000]; "seeds" = mean +- SD over training seeds. CI n/a: fewer than 5 episode slots carry the value, or more than 5% of the bootstrap replicates leave it undefined. Median time to fall = the time by which half of the episodes have fallen (Kaplan-Meier median, a non-fall censored at its horizon); ">= horizon" when fewer than half fall. Pooled CIs are stratified by training seed: they show the variation between episodes; "seeds" (mean +- SD) shows the variation between seeds.

Inputs:
- `edge_codes_test.npz`: infogail_like training seed 3 (rollout seed 0), K=2 conditions, E=3 episodes, 20 s at 100 Hz
- `edge_codes_sweep_switch.npz`: infogail_like training seed 3 (rollout seed 0), K=5 conditions, E=4 episodes, 20 s at 100 Hz

## Headline (commanded conditions)

| method | seeds | episodes | fall rate | median time to fall (s) | walking success | balanced stride accuracy | commanded-style success | FD to Neutral | FD to March | speed+turn classifier |
|---|---|---|---|---|---|---|---|---|---|---|
| infogail_like | 1 | 6 | 0.00 [CI n/a] | >= 20 (censored) | 1.00 [CI n/a] | 1.00 [CI n/a] | 1.00 [CI n/a] | 0.31 [CI n/a] | 0.48 [CI n/a] | 0.46 |
| expert reference (whole clips) | | 79+94 strides | 0 | | | 1.00 | | floor 0.41 (p95 0.91) | floor 0.68 (p95 1.08) | 0.50 |

FD = Frechet distance on the 9 standardized stride features between 30 random rollout strides and 30 random expert strides of the commanded style (median of 100 draws); the floor is the same quantity between two disjoint expert subsets (from expert_reference.json). Compare FD with the floor first: its CI repeats the estimate (median of 25 draws) on resampled episodes and is conservative (wider than the spread of the point value over repeated rollouts). The speed+turn classifier (speed, turn rate, signed turn rate) should be near 0.5: higher means the commanded styles also differ in speed or turning direction.

## Per commanded style (M2, M4, M5)

| method | style | episodes | strides | median stomp | stride accuracy | success | knee max (deg) | hip flexion max (deg) | swing clearance (cm) | elbow bend (deg) | cadence (steps/min) | touch-down speed (m/s) | speed (m/s) | turn rate (deg/s) | signed turn rate (deg/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **expert** | neutral | | 79 | -0.03 | 1.00 | | 62.7 | 27.9 | 4.1 | 5.8 | 87.0 | 0.30 | 0.71 | 31.2 | 1.2 |
| **expert** | stomp | | 94 | 0.99 | 1.00 | | 90.7 | 52.0 | 13.4 | 62.2 | 114.8 | 0.67 | 0.70 | 33.4 | -1.7 |
| infogail_like | neutral | 3 | 35 | -0.03 [CI n/a] | 1.00 [CI n/a] | 1.00 [CI n/a] | 62.5 [CI n/a] | 27.8 [CI n/a] | 4.1 [CI n/a] | 5.7 [CI n/a] | 86.3 [CI n/a] | 0.29 [CI n/a] | 0.74 [CI n/a] | 20.8 [CI n/a] | 4.4 [CI n/a] |
| infogail_like | stomp | 3 | 48 | 0.97 [CI n/a] | 1.00 [CI n/a] | 1.00 [CI n/a] | 90.4 [CI n/a] | 52.3 [CI n/a] | 13.2 [CI n/a] | 61.9 [CI n/a] | 114.3 [CI n/a] | 0.68 [CI n/a] | 0.71 [CI n/a] | 33.0 [CI n/a] | -9.4 [CI n/a] |

## Interpolation (M7)

| method | seed | sweep | ends (alpha 0 > 1) | alphas with strides | Spearman rho (medians) | rho (episodes) | span | largest jump / span | fall rate min-max |
|---|---|---|---|---|---|---|---|---|---|
| infogail_like | 3 | code0>code1 | stomp>neutral | 3 of 3 | 1.00 [CI n/a] | 0.95 | 1.00 | 0.64 [CI n/a] | 0.00-0.00 |
| infogail_like | pooled | code0>code1 | stomp>neutral | 3 of 3 | 1.00 [CI n/a] | 0.95 | 1.00 | 0.64 [CI n/a] | 0.00-0.00 |

rho and span use the median stomp_score per alpha, sign-flipped when the alpha = 0 end is March, so +1 / a positive span always mean a move toward the alpha = 1 style (ends unknown: as measured). Largest jump / span: 0.1 for an even ramp over 11 alphas, 1.0 for a single step; n/a when the span is below 0.1 (the command has almost no effect). An alpha without strides (all its episodes fall early) makes the span n/a if it is an end, and the largest jump n/a anywhere (a gap would merge two steps); rho then uses the alphas with strides. The CIs of rho and of the largest jump are n/a when an alpha has strides from fewer than 5 episodes.

## Switching (M8): command changes at the switch step

| method | seed | condition | episodes | fell before the switch | no fall within 5 s after | switched | switch success | latency (s) | latency (cycles) | rejected cycles after the switch | accuracy before | accuracy after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| infogail_like | 3 | switch code0>code1 (stomp>neutral) | 4 | 0.00 | 1.00 [CI n/a] | 1.00 [CI n/a] | 1.00 [CI n/a] | 2.0 [CI n/a] | 1.0 [CI n/a] | 3 of 25 | 1.00 | 1.00 |
| infogail_like | 3 | switch code1>code0 (neutral>stomp) | 4 | 0.00 | 1.00 [CI n/a] | 1.00 [CI n/a] | 1.00 [CI n/a] | 1.0 [CI n/a] | 0.0 [CI n/a] | 0 of 32 | 1.00 | 1.00 |
| infogail_like | pooled | switch code0>code1 (stomp>neutral) | 4 | 0.00 | 1.00 [CI n/a] | 1.00 [CI n/a] | 1.00 [CI n/a] | 2.0 [CI n/a] | 1.0 [CI n/a] | 3 of 25 | 1.00 | 1.00 |
| infogail_like | pooled | switch code1>code0 (neutral>stomp) | 4 | 0.00 | 1.00 [CI n/a] | 1.00 [CI n/a] | 1.00 [CI n/a] | 1.0 [CI n/a] | 0.0 [CI n/a] | 0 of 32 | 1.00 | 1.00 |

Rates are over all episodes: an episode that fell before the switch counts as not switched. Switch success = switched and no fall within the window after the switch. Switched = two consecutive gait cycles (left touch-down to left touch-down) after the switch are strides on the new side of 0.5; a cycle that the stride rules reject (an irregular transition step) counts as not switched. Latency = time from the switch to the first of those two cycles (median over switched episodes), and the number of post-switch cycles before it (0 = the first two cycles after the switch are already in the new style). A policy that returns to the old style after those two cycles still counts as switched: the accuracy after the switch shows it.

## Notes

- edge_codes_test.npz (infogail_like training seed 3): code map {'code0': 'stomp', 'code1': 'neutral'} from code_map.json (calibration rollout seed 1000, margin 1.03, bootstrap stability 1.00)
- WARNING edge_codes_sweep_switch.npz: switch condition 'switch code0>code1' was labelled 'neutral>stomp', but its condition vectors map to stomp>neutral under the code map; stomp>neutral is used
- edge_codes_sweep_switch.npz (infogail_like training seed 3): code map {'alpha=0.00 code0>code1': 'stomp', 'alpha=1.00 code0>code1': 'neutral', 'switch code0>code1': 'stomp>neutral', 'switch code1>code0': 'neutral>stomp'} from code_map.json (calibration rollout seed 1000, margin 1.03, bootstrap stability 1.00)
- alpha = 0 / 1 sweep ends are not counted as base conditions of infogail_like seed 3 (the base conditions are in another file; they are still used in M7)
- M2-M5 use only strides before a fall, so a method that falls often is scored on its surviving episodes (survivor bias): read them next to the fall rate, walking success and the stride counts. Commanded-style success counts a fall as a failure.
- Never used: the policy posterior Q(c|s), the discriminator, the fork's lockstep validation measures.
