# Evaluation report

Analysis window: drop the first 2 s and the 0.5 s before a fall; fall = first of non-finite qpos, a root quaternion with norm outside 1 +- 0.1, absorbing, alive False, pelvis tilt > 30 deg; walking success = no fall and >= 5 strides; stomp threshold 0.5. Values: pooled over seeds, [95% cluster-bootstrap CI over episodes, B = 1000]; "seeds" = mean +- SD over training seeds. CI n/a: fewer than 5 episode slots carry the value, or more than 5% of the bootstrap replicates leave it undefined. Median time to fall = the time by which half of the episodes have fallen (Kaplan-Meier median, a non-fall censored at its horizon); ">= horizon" when fewer than half fall. Pooled CIs are stratified by training seed: they show the variation between episodes; "seeds" (mean +- SD) shows the variation between seeds.

Inputs:
- `expert_rollouts_20s.npz`: expert training seed 0 (rollout seed 0), K=2 conditions, E=5 episodes, 20 s at 100 Hz
- `langD21_s13_alpha.npz`: LANG-langD21_s13 training seed 13 (rollout seed 0), K=11 conditions, E=32 episodes, 20 s at 100 Hz
- `langD21_s13_switch.npz`: LANG-langD21_s13 training seed 13 (rollout seed 0), K=2 conditions, E=32 episodes, 20 s at 100 Hz

## Headline (commanded conditions)

| method | seeds | episodes | fall rate | median time to fall (s) | walking success | balanced stride accuracy | commanded-style success | FD to Neutral | FD to March | speed+turn classifier |
|---|---|---|---|---|---|---|---|---|---|---|
| expert | 1 | 10 | 0.00 [0.00, 0.00] | >= 20 (censored) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.25 [CI n/a] | 0.48 [CI n/a] | 0.48 |
| LANG-langD21_s13 | 1 | 64 | 0.11 [0.02, 0.22] | >= 20 (censored) | 0.89 [0.78, 0.98] | 1.00 [1.00, 1.00] | 0.89 [0.78, 0.98] | 3.66 [3.51, 3.85] | 6.07 [5.72, 6.36] | 1.00 |
| expert reference (whole clips) | | 79+94 strides | 0 | | | 1.00 | | floor 0.41 (p95 0.91) | floor 0.68 (p95 1.08) | 0.50 |

FD = Frechet distance on the 9 standardized stride features between 30 random rollout strides and 30 random expert strides of the commanded style (median of 100 draws); the floor is the same quantity between two disjoint expert subsets (from expert_reference.json). Compare FD with the floor first: its CI repeats the estimate (median of 25 draws) on resampled episodes and is conservative (wider than the spread of the point value over repeated rollouts). The speed+turn classifier (speed, turn rate, signed turn rate) should be near 0.5: higher means the commanded styles also differ in speed or turning direction.

## Per commanded style (M2, M4, M5)

| method | style | episodes | strides | median stomp | stride accuracy | success | knee max (deg) | hip flexion max (deg) | swing clearance (cm) | elbow bend (deg) | cadence (steps/min) | touch-down speed (m/s) | speed (m/s) | turn rate (deg/s) | signed turn rate (deg/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **expert** | neutral | | 79 | -0.03 | 1.00 | | 62.7 | 27.9 | 4.1 | 5.8 | 87.0 | 0.30 | 0.71 | 31.2 | 1.2 |
| **expert** | stomp | | 94 | 0.99 | 1.00 | | 90.7 | 52.0 | 13.4 | 62.2 | 114.8 | 0.67 | 0.70 | 33.4 | -1.7 |
| expert | neutral | 5 | 57 | -0.03 [-0.04, -0.02] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 62.5 [62.3, 62.9] | 27.9 [27.2, 28.1] | 4.1 [3.6, 4.2] | 5.7 [5.6, 5.9] | 87.0 [86.3, 87.6] | 0.30 [0.29, 0.31] | 0.74 [0.69, 0.77] | 25.6 [16.3, 31.5] | 2.9 [-23.5, 16.3] |
| expert | stomp | 5 | 77 | 0.97 [0.95, 1.02] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 90.7 [89.5, 91.8] | 51.9 [50.3, 52.8] | 13.4 [12.9, 13.6] | 61.9 [58.6, 63.3] | 114.3 [113.2, 116.5] | 0.67 [0.64, 0.72] | 0.71 [0.67, 0.76] | 33.1 [27.6, 36.7] | -0.6 [-11.1, 11.9] |
| LANG-langD21_s13 | neutral | 32 | 329 | -0.11 [-0.11, -0.11] | 1.00 [1.00, 1.00] | 0.88 [0.76, 0.97] | 51.0 [51.0, 51.1] | 30.4 [30.4, 30.5] | 4.5 [4.5, 4.6] | 3.4 [3.4, 3.4] | 86.3 [86.3, 86.3] | 0.30 [0.30, 0.30] | 0.66 [0.66, 0.66] | 0.1 [0.1, 0.2] | -0.0 [-0.0, 0.0] |
| LANG-langD21_s13 | stomp | 32 | 487 | 0.85 [0.85, 0.85] | 1.00 [1.00, 1.00] | 0.91 [0.81, 1.00] | 86.3 [86.3, 86.4] | 46.6 [46.6, 46.6] | 13.2 [13.2, 13.2] | 45.3 [45.3, 45.3] | 117.6 [117.6, 117.6] | 0.72 [0.72, 0.72] | 0.64 [0.64, 0.64] | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.0] |

## Language (M6): balanced over the two styles, chance = 0.50

| method | training templates: texts | stride accuracy | success | held-out paraphrases: texts | stride accuracy | success |
|---|---|---|---|---|---|---|
| LANG-langD21_s13 | 2 | 1.00 [1.00, 1.00] | 0.89 [0.78, 0.98] | 0 | n/a | n/a |

## Interpolation (M7)

| method | seed | sweep | ends (alpha 0 > 1) | alphas with strides | Spearman rho (medians) | rho (episodes) | span | largest jump / span | fall rate min-max |
|---|---|---|---|---|---|---|---|---|---|
| LANG-langD21_s13 | 13 | neutral_t1>stomp_t1 | neutral>stomp | 11 of 11 | 1.00 [1.00, 1.00] | 1.00 | 0.96 | 0.17 [0.17, 0.18] | 0.09-0.12 |
| LANG-langD21_s13 | pooled | neutral_t1>stomp_t1 | neutral>stomp | 11 of 11 | 1.00 [1.00, 1.00] | 1.00 | 0.96 | 0.17 [0.17, 0.18] | 0.09-0.12 |

rho and span use the median stomp_score per alpha, sign-flipped when the alpha = 0 end is March, so +1 / a positive span always mean a move toward the alpha = 1 style (ends unknown: as measured). Largest jump / span: 0.1 for an even ramp over 11 alphas, 1.0 for a single step; n/a when the span is below 0.1 (the command has almost no effect). An alpha without strides (all its episodes fall early) makes the span n/a if it is an end, and the largest jump n/a anywhere (a gap would merge two steps); rho then uses the alphas with strides. The CIs of rho and of the largest jump are n/a when an alpha has strides from fewer than 5 episodes.

## Switching (M8): command changes at the switch step

| method | seed | condition | episodes | fell before the switch | no fall within 5 s after | switched | switch success | latency (s) | latency (cycles) | rejected cycles after the switch | accuracy before | accuracy after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LANG-langD21_s13 | 13 | switch neutral_t1>stomp_t1 at 10s (neutral>stomp) | 32 | 0.12 | 0.88 [0.75, 0.97] | 0.88 [0.75, 0.97] | 0.88 [0.75, 0.97] | 0.5 [0.2, 0.6] | 0.0 [0.0, 0.0] | 0 of 250 | 1.00 | 1.00 |
| LANG-langD21_s13 | 13 | switch stomp_t1>neutral_t1 at 10s (stomp>neutral) | 32 | 0.09 | 0.91 [0.78, 1.00] | 0.91 [0.78, 1.00] | 0.91 [0.78, 1.00] | 0.7 [0.5, 0.9] | 0.0 [0.0, 0.0] | 0 of 174 | 1.00 | 1.00 |
| LANG-langD21_s13 | pooled | switch neutral_t1>stomp_t1 at 10s (neutral>stomp) | 32 | 0.12 | 0.88 [0.75, 0.97] | 0.88 [0.75, 0.97] | 0.88 [0.75, 0.97] | 0.5 [0.2, 0.6] | 0.0 [0.0, 0.0] | 0 of 250 | 1.00 | 1.00 |
| LANG-langD21_s13 | pooled | switch stomp_t1>neutral_t1 at 10s (stomp>neutral) | 32 | 0.09 | 0.91 [0.78, 1.00] | 0.91 [0.78, 1.00] | 0.91 [0.78, 1.00] | 0.7 [0.5, 0.9] | 0.0 [0.0, 0.0] | 0 of 174 | 1.00 | 1.00 |

Rates are over all episodes: an episode that fell before the switch counts as not switched. Switch success = switched and no fall within the window after the switch. Switched = two consecutive gait cycles (left touch-down to left touch-down) after the switch are strides on the new side of 0.5; a cycle that the stride rules reject (an irregular transition step) counts as not switched. Latency = time from the switch to the first of those two cycles (median over switched episodes), and the number of post-switch cycles before it (0 = the first two cycles after the switch are already in the new style). A policy that returns to the old style after those two cycles still counts as switched: the accuracy after the switch shows it.

## Notes

- M2-M5 use only strides before a fall, so a method that falls often is scored on its surviving episodes (survivor bias): read them next to the fall rate, walking success and the stride counts. Commanded-style success counts a fall as a failure.
- Never used: the policy posterior Q(c|s), the discriminator, the fork's lockstep validation measures.
