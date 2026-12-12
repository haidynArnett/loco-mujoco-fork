# Evaluation report

Analysis window: drop the first 2 s and the 0.5 s before a fall; fall = first of non-finite qpos, a root quaternion with norm outside 1 +- 0.1, absorbing, alive False, pelvis tilt > 30 deg; walking success = no fall and >= 5 strides; stomp threshold 0.5. Values: pooled over seeds, [95% cluster-bootstrap CI over episodes, B = 1000]; "seeds" = mean +- SD over training seeds. CI n/a: fewer than 5 episode slots carry the value, or more than 5% of the bootstrap replicates leave it undefined. Median time to fall = the time by which half of the episodes have fallen (Kaplan-Meier median, a non-fall censored at its horizon); ">= horizon" when fewer than half fall. Pooled CIs are stratified by training seed: they show the variation between episodes; "seeds" (mean +- SD) shows the variation between seeds.

Inputs:
- `expert_rollouts_20s.npz`: expert training seed 0 (rollout seed 0), K=2 conditions, E=5 episodes, 20 s at 100 Hz
- `i3det_Kgpind_ctr_spd5_s8.npz`: InfoGAIL-K-v3-gpind-center-speed5-det training seed 8 (rollout seed 0), K=2 conditions, E=32 episodes, 20 s at 100 Hz

## Headline (commanded conditions)

| method | seeds | episodes | fall rate | median time to fall (s) | walking success | balanced stride accuracy | commanded-style success | FD to Neutral | FD to March | speed+turn classifier |
|---|---|---|---|---|---|---|---|---|---|---|
| expert | 1 | 10 | 0.00 [0.00, 0.00] | >= 20 (censored) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.25 [CI n/a] | 0.48 [CI n/a] | 0.48 |
| InfoGAIL-K-v3-gpind-center-speed5-det | 1 | 64 | 0.08 [0.00, 0.19] | >= 20 (censored) | 0.92 [0.81, 1.00] | 1.00 [1.00, 1.00] | 0.92 [0.81, 1.00] | 6.14 [5.89, 6.31] | 10.92 [10.39, 11.20] | 1.00 |
| expert reference (whole clips) | | 79+94 strides | 0 | | | 1.00 | | floor 0.41 (p95 0.91) | floor 0.68 (p95 1.08) | 0.50 |

FD = Frechet distance on the 9 standardized stride features between 30 random rollout strides and 30 random expert strides of the commanded style (median of 100 draws); the floor is the same quantity between two disjoint expert subsets (from expert_reference.json). Compare FD with the floor first: its CI repeats the estimate (median of 25 draws) on resampled episodes and is conservative (wider than the spread of the point value over repeated rollouts). The speed+turn classifier (speed, turn rate, signed turn rate) should be near 0.5: higher means the commanded styles also differ in speed or turning direction.

## Per commanded style (M2, M4, M5)

| method | style | episodes | strides | median stomp | stride accuracy | success | knee max (deg) | hip flexion max (deg) | swing clearance (cm) | elbow bend (deg) | cadence (steps/min) | touch-down speed (m/s) | speed (m/s) | turn rate (deg/s) | signed turn rate (deg/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **expert** | neutral | | 79 | -0.03 | 1.00 | | 62.7 | 27.9 | 4.1 | 5.8 | 87.0 | 0.30 | 0.71 | 31.2 | 1.2 |
| **expert** | stomp | | 94 | 0.99 | 1.00 | | 90.7 | 52.0 | 13.4 | 62.2 | 114.8 | 0.67 | 0.70 | 33.4 | -1.7 |
| expert | neutral | 5 | 57 | -0.03 [-0.04, -0.02] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 62.5 [62.3, 62.9] | 27.9 [27.2, 28.1] | 4.1 [3.6, 4.2] | 5.7 [5.6, 5.9] | 87.0 [86.3, 87.6] | 0.30 [0.29, 0.31] | 0.74 [0.69, 0.77] | 25.6 [16.3, 31.5] | 2.9 [-23.5, 16.3] |
| expert | stomp | 5 | 77 | 0.97 [0.95, 1.02] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 90.7 [89.5, 91.8] | 51.9 [50.3, 52.8] | 13.4 [12.9, 13.6] | 61.9 [58.6, 63.3] | 114.3 [113.2, 116.5] | 0.67 [0.64, 0.72] | 0.71 [0.67, 0.76] | 33.1 [27.6, 36.7] | -0.6 [-11.1, 11.9] |
| InfoGAIL-K-v3-gpind-center-speed5-det | neutral | 32 | 346 | -0.09 [-0.09, -0.09] | 1.00 [1.00, 1.00] | 0.91 [0.78, 1.00] | 55.1 [55.1, 55.1] | 31.6 [31.6, 31.6] | 3.4 [3.4, 3.4] | 12.9 [12.9, 13.0] | 87.0 [87.0, 87.0] | 0.23 [0.23, 0.23] | 0.63 [0.63, 0.63] | 0.0 [0.0, 0.0] | -0.0 [-0.0, -0.0] |
| InfoGAIL-K-v3-gpind-center-speed5-det | stomp | 32 | 496 | 1.01 [1.00, 1.01] | 1.00 [1.00, 1.00] | 0.94 [0.84, 1.00] | 89.8 [89.7, 89.8] | 53.1 [53.1, 53.1] | 13.8 [13.8, 13.8] | 64.5 [64.5, 64.6] | 116.5 [116.5, 116.5] | 0.97 [0.97, 0.97] | 0.65 [0.65, 0.65] | 0.1 [0.1, 0.1] | 0.0 [0.0, 0.0] |

## Notes

- i3det_Kgpind_ctr_spd5_s8.npz: targets set at recording from --code-map code_map_i3det_Kgpind_ctr_spd5_s8.json (calibration rollout seed 1000, margin 1.09, bootstrap stability 1.00)
- M2-M5 use only strides before a fall, so a method that falls often is scored on its surviving episodes (survivor bias): read them next to the fall rate, walking success and the stride counts. Commanded-style success counts a fall as a failure.
- Never used: the policy posterior Q(c|s), the discriminator, the fork's lockstep validation measures.
