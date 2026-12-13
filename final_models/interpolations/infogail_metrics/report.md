# Evaluation report

Analysis window: drop the first 2 s and the 0.5 s before a fall; fall = first of non-finite qpos, a root quaternion with norm outside 1 +- 0.1, absorbing, alive False, pelvis tilt > 30 deg; walking success = no fall and >= 5 strides; stomp threshold 0.5. Values: pooled over seeds, [95% cluster-bootstrap CI over episodes, B = 1000]; "seeds" = mean +- SD over training seeds. CI n/a: fewer than 5 episode slots carry the value, or more than 5% of the bootstrap replicates leave it undefined. Median time to fall = the time by which half of the episodes have fallen (Kaplan-Meier median, a non-fall censored at its horizon); ">= horizon" when fewer than half fall. Pooled CIs are stratified by training seed: they show the variation between episodes; "seeds" (mean +- SD) shows the variation between seeds.

Inputs:
- `infogail_interpolation.npz`: InfoGAIL training seed 0 (rollout seed 0), K=5 conditions, E=16 episodes, 20 s at 100 Hz

## Headline (commanded conditions)

| method | seeds | episodes | fall rate | median time to fall (s) | walking success | balanced stride accuracy | commanded-style success | FD to Neutral | FD to March | speed+turn classifier |
|---|---|---|---|---|---|---|---|---|---|---|
| InfoGAIL | 1 | 32 | 0.06 [0.00, 0.19] | >= 20 (censored) | 0.94 [0.81, 1.00] | 1.00 [1.00, 1.00] | 0.94 [0.81, 1.00] | 10.48 [10.13, 10.84] | 19.29 [18.46, 19.67] | 1.00 |
| expert reference (whole clips) | | 79+94 strides | 0 | | | 1.00 | | floor 0.41 (p95 0.91) | floor 0.68 (p95 1.08) | 0.50 |

FD = Frechet distance on the 9 standardized stride features between 30 random rollout strides and 30 random expert strides of the commanded style (median of 100 draws); the floor is the same quantity between two disjoint expert subsets (from expert_reference.json). Compare FD with the floor first: its CI repeats the estimate (median of 25 draws) on resampled episodes and is conservative (wider than the spread of the point value over repeated rollouts). The speed+turn classifier (speed, turn rate, signed turn rate) should be near 0.5: higher means the commanded styles also differ in speed or turning direction.

## Per commanded style (M2, M4, M5)

| method | style | episodes | strides | median stomp | stride accuracy | success | knee max (deg) | hip flexion max (deg) | swing clearance (cm) | elbow bend (deg) | cadence (steps/min) | touch-down speed (m/s) | speed (m/s) | turn rate (deg/s) | signed turn rate (deg/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **expert** | neutral | | 79 | -0.03 | 1.00 | | 62.7 | 27.9 | 4.1 | 5.8 | 87.0 | 0.30 | 0.71 | 31.2 | 1.2 |
| **expert** | stomp | | 94 | 0.99 | 1.00 | | 90.7 | 52.0 | 13.4 | 62.2 | 114.8 | 0.67 | 0.70 | 33.4 | -1.7 |
| InfoGAIL | neutral | 16 | 223 | -0.20 [-0.20, -0.20] | 1.00 [1.00, 1.00] | 0.94 [0.81, 1.00] | 49.8 [49.8, 49.9] | 29.2 [29.2, 29.2] | 2.8 [2.8, 2.8] | 8.6 [8.6, 8.6] | 105.3 [105.3, 105.3] | 0.21 [0.21, 0.21] | 0.61 [0.61, 0.61] | 0.1 [0.0, 0.1] | 0.0 [-0.0, 0.0] |
| InfoGAIL | stomp | 16 | 248 | 1.21 [1.21, 1.21] | 1.00 [1.00, 1.00] | 0.94 [0.81, 1.00] | 96.8 [96.7, 96.8] | 51.3 [51.3, 51.3] | 17.7 [17.7, 17.8] | 67.9 [67.9, 67.9] | 116.5 [116.5, 116.5] | 0.76 [0.76, 0.76] | 0.64 [0.64, 0.64] | 0.2 [0.2, 0.2] | 0.0 [-0.0, 0.1] |

## Interpolation (M7)

| method | seed | sweep | ends (alpha 0 > 1) | alphas with strides | Spearman rho (medians) | rho (episodes) | span | largest jump / span | fall rate min-max |
|---|---|---|---|---|---|---|---|---|---|
| InfoGAIL | 0 | code1>code0 | neutral>stomp | 5 of 5 | 1.00 [1.00, 1.00] | 0.98 | 1.41 | 0.52 [0.52, 0.52] | 0.06-0.06 |
| InfoGAIL | pooled | code1>code0 | neutral>stomp | 5 of 5 | 1.00 [1.00, 1.00] | 0.98 | 1.41 | 0.52 [0.52, 0.52] | 0.06-0.06 |

rho and span use the median stomp_score per alpha, sign-flipped when the alpha = 0 end is March, so +1 / a positive span always mean a move toward the alpha = 1 style (ends unknown: as measured). Largest jump / span: 0.1 for an even ramp over 11 alphas, 1.0 for a single step; n/a when the span is below 0.1 (the command has almost no effect). An alpha without strides (all its episodes fall early) makes the span n/a if it is an end, and the largest jump n/a anywhere (a gap would merge two steps); rho then uses the alphas with strides. The CIs of rho and of the largest jump are n/a when an alpha has strides from fewer than 5 episodes.

## Notes

- infogail_interpolation.npz: targets set at recording from --code-map infogail_code_map.json (calibration rollout seed 1000, margin 1.41, bootstrap stability 1.00)
- M2-M5 use only strides before a fall, so a method that falls often is scored on its surviving episodes (survivor bias): read them next to the fall rate, walking success and the stride counts. Commanded-style success counts a fall as a failure.
- Never used: the policy posterior Q(c|s), the discriminator, the fork's lockstep validation measures.
