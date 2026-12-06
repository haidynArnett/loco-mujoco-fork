# Evaluation report

Analysis window: drop the first 2 s and the 0.5 s before a fall; fall = first of non-finite qpos, a root quaternion with norm outside 1 +- 0.1, absorbing, alive False, pelvis tilt > 30 deg; walking success = no fall and >= 5 strides; stomp threshold 0.5. Values: pooled over seeds, [95% cluster-bootstrap CI over episodes, B = 1000]; "seeds" = mean +- SD over training seeds. CI n/a: fewer than 5 episode slots carry the value, or more than 5% of the bootstrap replicates leave it undefined. Median time to fall = the time by which half of the episodes have fallen (Kaplan-Meier median, a non-fall censored at its horizon); ">= horizon" when fewer than half fall. Pooled CIs are stratified by training seed: they show the variation between episodes; "seeds" (mean +- SD) shows the variation between seeds.

Inputs:
- `edge_all_fall_1s.npz`: falls_within_1s training seed 0 (rollout seed 0), K=2 conditions, E=5 episodes, 20 s at 100 Hz
- `edge_gail_like.npz`: gail_like training seed 0 (rollout seed 0), K=1 conditions, E=5 episodes, 20 s at 100 Hz
- `edge_nan_frames.npz`: nan_frames training seed 0 (rollout seed 0), K=2 conditions, E=5 episodes, 20 s at 100 Hz
- `edge_codes_test.npz`: infogail_like training seed 3 (rollout seed 0), K=2 conditions, E=3 episodes, 20 s at 100 Hz
- `edge_text.npz`: text_like training seed 0 (rollout seed 0), K=5 conditions, E=5 episodes, 20 s at 100 Hz

## Headline (commanded conditions)

| method | seeds | episodes | fall rate | median time to fall (s) | walking success | balanced stride accuracy | commanded-style success | FD to Neutral | FD to March | speed+turn classifier |
|---|---|---|---|---|---|---|---|---|---|---|
| falls_within_1s | 1 | 10 | 1.00 [1.00, 1.00] | 0.7 [0.5, 0.7] | 0.00 [0.00, 0.00] | n/a | 0.00 [0.00, 0.00] | n/a | n/a | n/a |
| gail_like (as if commanded) | 1 | 5 | 0.00 [0.00, 0.00] | >= 20 (censored) | 1.00 [1.00, 1.00] | 0.50 [0.50, 0.50] | 0.50 [0.50, 0.50] | 0.25 [CI n/a] | 25.26 [CI n/a] | n/a |
| nan_frames | 1 | 10 | 0.40 [0.10, 0.70] | >= 20 (censored) | 0.60 [0.30, 0.90] | 1.00 [1.00, 1.00] | 0.60 [0.30, 0.90] | 0.25 [CI n/a] | 0.54 [CI n/a] | 0.49 |
| infogail_like | 1 | 6 | 0.00 [CI n/a] | >= 20 (censored) | 1.00 [CI n/a] | n/a | n/a | n/a | n/a | n/a |
| text_like | 1 | 25 | 0.00 [0.00, 0.00] | >= 20 (censored) | 1.00 [1.00, 1.00] | 0.79 [0.78, 0.79] | 0.75 [0.75, 0.75] | 0.35 [0.29, 1.02] | 8.68 [7.98, 9.92] | 0.50 |
| expert reference (whole clips) | | 79+94 strides | 0 | | | 1.00 | | floor 0.41 (p95 0.91) | floor 0.68 (p95 1.08) | 0.50 |

FD = Frechet distance on the 9 standardized stride features between 30 random rollout strides and 30 random expert strides of the commanded style (median of 100 draws); the floor is the same quantity between two disjoint expert subsets (from expert_reference.json). Compare FD with the floor first: its CI repeats the estimate (median of 25 draws) on resampled episodes and is conservative (wider than the spread of the point value over repeated rollouts). The speed+turn classifier (speed, turn rate, signed turn rate) should be near 0.5: higher means the commanded styles also differ in speed or turning direction.

## Per commanded style (M2, M4, M5)

| method | style | episodes | strides | median stomp | stride accuracy | success | knee max (deg) | hip flexion max (deg) | swing clearance (cm) | elbow bend (deg) | cadence (steps/min) | touch-down speed (m/s) | speed (m/s) | turn rate (deg/s) | signed turn rate (deg/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **expert** | neutral | | 79 | -0.03 | 1.00 | | 62.7 | 27.9 | 4.1 | 5.8 | 87.0 | 0.30 | 0.71 | 31.2 | 1.2 |
| **expert** | stomp | | 94 | 0.99 | 1.00 | | 90.7 | 52.0 | 13.4 | 62.2 | 114.8 | 0.67 | 0.70 | 33.4 | -1.7 |
| falls_within_1s | neutral | 5 | 0 | n/a | n/a | 0.00 [0.00, 0.00] | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| falls_within_1s | stomp | 5 | 0 | n/a | n/a | 0.00 [0.00, 0.00] | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| gail_like | neutral (as if) | 5 | 57 | -0.03 [-0.04, -0.02] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 62.5 [62.3, 62.9] | 27.9 [27.2, 28.1] | 4.1 [3.6, 4.2] | 5.7 [5.6, 5.9] | 87.0 [86.3, 87.6] | 0.30 [0.29, 0.31] | 0.74 [0.69, 0.77] | 25.6 [16.3, 31.5] | 2.9 [-23.5, 16.3] |
| gail_like | stomp (as if) | 5 | 57 | -0.03 [-0.04, -0.02] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 62.5 [62.3, 62.9] | 27.9 [27.2, 28.1] | 4.1 [3.6, 4.2] | 5.7 [5.6, 5.9] | 87.0 [86.3, 87.6] | 0.30 [0.29, 0.31] | 0.74 [0.69, 0.77] | 25.6 [16.3, 31.5] | 2.9 [-23.5, 16.3] |
| nan_frames | neutral | 5 | 38 | -0.03 [-0.05, -0.03] | 1.00 [1.00, 1.00] | 0.40 [0.00, 0.80] | 62.6 [62.6, 62.9] | 27.8 [26.9, 28.0] | 4.0 [3.6, 4.1] | 5.7 [5.1, 6.1] | 87.6 [87.0, 87.6] | 0.31 [0.30, 0.31] | 0.76 [0.67, 0.78] | 26.6 [11.7, 29.9] | -2.8 [-25.6, 15.0] |
| nan_frames | stomp | 5 | 63 | 0.97 [0.94, 1.03] | 1.00 [1.00, 1.00] | 0.80 [0.40, 1.00] | 90.7 [89.5, 92.0] | 51.1 [49.9, 52.6] | 13.2 [12.9, 13.5] | 62.2 [58.6, 63.3] | 115.4 [114.3, 116.5] | 0.67 [0.63, 0.72] | 0.71 [0.63, 0.76] | 34.2 [33.7, 36.7] | 3.1 [-8.9, 17.3] |
| text_like | neutral | 15 | 171 | -0.03 [-0.04, -0.02] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 62.5 [62.3, 62.9] | 27.9 [27.2, 28.1] | 4.1 [3.6, 4.2] | 5.7 [5.6, 5.9] | 87.0 [86.3, 87.6] | 0.30 [0.29, 0.31] | 0.74 [0.69, 0.77] | 25.6 [16.3, 31.5] | 2.9 [-23.5, 16.3] |
| text_like | stomp | 10 | 134 | 0.84 [0.77, 0.87] | 0.57 [0.56, 0.59] | 0.50 [0.50, 0.50] | 86.1 [82.2, 86.7] | 47.8 [46.1, 50.1] | 11.0 [10.9, 11.5] | 56.3 [52.5, 59.7] | 110.1 [108.1, 112.1] | 0.56 [0.52, 0.62] | 0.71 [0.68, 0.76] | 28.2 [19.8, 33.5] | 1.2 [-11.1, 8.7] |

## Language (M6): balanced over the two styles, chance = 0.50

| method | training templates: texts | stride accuracy | success | held-out paraphrases: texts | stride accuracy | success |
|---|---|---|---|---|---|---|
| text_like | 2 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 2 | 0.50 [0.50, 0.50] | 0.50 [0.50, 0.50] |

## Notes

- edge_codes_test.npz (infogail_like training seed 3): conditions ['code0', 'code1'] have no target style (InfoGAIL codes?); M2 is not computed for them. Map them with map_codes.py on a separate calibration run and pass --code-map.
- 1 texts are neither training templates nor held-out paraphrases of text_eval.json; they count in M1/M2 but not in M6: skip along merrily
- M2-M5 use only strides before a fall, so a method that falls often is scored on its surviving episodes (survivor bias): read them next to the fall rate, walking success and the stride counts. Commanded-style success counts a fall as a failure.
- Rows "as if commanded": an unconditioned policy (d = 0) scored against both commands; by construction its balanced stride accuracy is 0.50 (n/a when it has no strides) and its commanded-style success is half its walking success.
- text_like: the headline M2 (and M1, M3-M5) pools the training templates and the held-out paraphrases; M6 gives them separately.
- Never used: the policy posterior Q(c|s), the discriminator, the fork's lockstep validation measures.
