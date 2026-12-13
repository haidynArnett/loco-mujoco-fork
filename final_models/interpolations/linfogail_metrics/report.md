# Evaluation report

Analysis window: drop the first 2 s and the 0.5 s before a fall; fall = first of non-finite qpos, a root quaternion with norm outside 1 +- 0.1, absorbing, alive False, pelvis tilt > 30 deg; walking success = no fall and >= 5 strides; stomp threshold 0.5. Values: pooled over seeds, [95% cluster-bootstrap CI over episodes, B = 1000]; "seeds" = mean +- SD over training seeds. CI n/a: fewer than 5 episode slots carry the value, or more than 5% of the bootstrap replicates leave it undefined. Median time to fall = the time by which half of the episodes have fallen (Kaplan-Meier median, a non-fall censored at its horizon); ">= horizon" when fewer than half fall. Pooled CIs are stratified by training seed: they show the variation between episodes; "seeds" (mean +- SD) shows the variation between seeds.

Inputs:
- `linfogail_interpolation.npz`: LInfoGAIL training seed 0 (rollout seed 0), K=5 conditions, E=16 episodes, 20 s at 100 Hz

## Headline (commanded conditions)

| method | seeds | episodes | fall rate | median time to fall (s) | walking success | balanced stride accuracy | commanded-style success | FD to Neutral | FD to March | speed+turn classifier |
|---|---|---|---|---|---|---|---|---|---|---|
| LInfoGAIL | 1 | 32 | 0.06 [0.00, 0.19] | >= 20 (censored) | 0.94 [0.81, 1.00] | 0.94 [0.92, 0.95] | 0.94 [0.81, 1.00] | 33.67 [32.94, 34.06] | 21.25 [20.49, 21.62] | 1.00 |
| expert reference (whole clips) | | 79+94 strides | 0 | | | 1.00 | | floor 0.41 (p95 0.91) | floor 0.68 (p95 1.08) | 0.50 |

FD = Frechet distance on the 9 standardized stride features between 30 random rollout strides and 30 random expert strides of the commanded style (median of 100 draws); the floor is the same quantity between two disjoint expert subsets (from expert_reference.json). Compare FD with the floor first: its CI repeats the estimate (median of 25 draws) on resampled episodes and is conservative (wider than the spread of the point value over repeated rollouts). The speed+turn classifier (speed, turn rate, signed turn rate) should be near 0.5: higher means the commanded styles also differ in speed or turning direction.

## Per commanded style (M2, M4, M5)

| method | style | episodes | strides | median stomp | stride accuracy | success | knee max (deg) | hip flexion max (deg) | swing clearance (cm) | elbow bend (deg) | cadence (steps/min) | touch-down speed (m/s) | speed (m/s) | turn rate (deg/s) | signed turn rate (deg/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **expert** | neutral | | 79 | -0.03 | 1.00 | | 62.7 | 27.9 | 4.1 | 5.8 | 87.0 | 0.30 | 0.71 | 31.2 | 1.2 |
| **expert** | stomp | | 94 | 0.99 | 1.00 | | 90.7 | 52.0 | 13.4 | 62.2 | 114.8 | 0.67 | 0.70 | 33.4 | -1.7 |
| LInfoGAIL | neutral | 16 | 226 | -0.28 [-0.28, -0.28] | 1.00 [1.00, 1.00] | 0.94 [0.81, 1.00] | 40.0 [40.0, 40.0] | 31.6 [31.5, 31.6] | 3.1 [3.1, 3.1] | -14.9 [-14.9, -14.8] | 108.1 [108.1, 108.1] | 0.18 [0.18, 0.18] | 0.62 [0.62, 0.62] | 0.2 [0.1, 0.2] | -0.0 [-0.0, 0.0] |
| LInfoGAIL | stomp | 16 | 276 | 0.50 [0.50, 0.51] | 0.88 [0.85, 0.90] | 0.94 [0.81, 1.00] | 74.0 [74.0, 74.0] | 44.3 [44.3, 44.3] | 8.6 [8.6, 8.6] | 45.2 [45.2, 45.2] | 130.4 [130.4, 130.4] | 0.58 [0.58, 0.58] | 0.65 [0.65, 0.65] | 0.1 [0.1, 0.1] | -0.0 [-0.1, -0.0] |

## Language (M6): balanced over the two styles, chance = 0.50

| method | training templates: texts | stride accuracy | success | held-out paraphrases: texts | stride accuracy | success |
|---|---|---|---|---|---|---|
| LInfoGAIL | 2 | 0.94 [0.92, 0.95] | 0.94 [0.81, 1.00] | 0 | n/a | n/a |

## Interpolation (M7)

| method | seed | sweep | ends (alpha 0 > 1) | alphas with strides | Spearman rho (medians) | rho (episodes) | span | largest jump / span | fall rate min-max |
|---|---|---|---|---|---|---|---|---|---|
| LInfoGAIL | 0 | walking_text>marching_text | neutral>stomp | 5 of 5 | 0.60 [0.60, 0.60] | 0.62 | 0.78 | 0.92 [0.92, 0.92] | 0.06-0.31 |
| LInfoGAIL | pooled | walking_text>marching_text | neutral>stomp | 5 of 5 | 0.60 [0.60, 0.60] | 0.62 | 0.78 | 0.92 [0.92, 0.92] | 0.06-0.31 |

rho and span use the median stomp_score per alpha, sign-flipped when the alpha = 0 end is March, so +1 / a positive span always mean a move toward the alpha = 1 style (ends unknown: as measured). Largest jump / span: 0.1 for an even ramp over 11 alphas, 1.0 for a single step; n/a when the span is below 0.1 (the command has almost no effect). An alpha without strides (all its episodes fall early) makes the span n/a if it is an end, and the largest jump n/a anywhere (a gap would merge two steps); rho then uses the alphas with strides. The CIs of rho and of the largest jump are n/a when an alpha has strides from fewer than 5 episodes.

## Notes

- M2-M5 use only strides before a fall, so a method that falls often is scored on its surviving episodes (survivor bias): read them next to the fall rate, walking success and the stride counts. Commanded-style success counts a fall as a failure.
- Never used: the policy posterior Q(c|s), the discriminator, the fork's lockstep validation measures.
