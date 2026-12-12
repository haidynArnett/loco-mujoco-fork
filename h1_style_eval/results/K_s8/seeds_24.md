# K: all 24 training seeds

`conf_K.yaml` with seeds s0–s23 (`experiment.seed_offset` = 10 × N), deterministic training, recorded and scored as
in `README.md`. A seed passes only if all four checks hold. Style labels are used only in these checks, never in
training.

1. `balanced_stride_acc` ≥ 0.995.
2. `fall_rate` ≤ 0.15 (both codes together).
3. The code mapped to Neutral: pelvis height median ≥ 1.03 m, knee angle median ≤ 25°, step length
   (speed / cadence) ≥ 0.30 m, cadence ≤ 110 steps/min, `fd_neutral` ≤ 19.8.
4. The code mapped to March: median `stomp_score` ≥ 0.5 on each leg.

10 of 24 passed (Wilson 95% interval 0.24–0.61). Among them s8 has the lowest `fall_rate` and the lowest
`fd_neutral + fd_stomp`.

`balanced_stride_acc`, `fall_rate`, `fd_neutral` and `fd_stomp` (stomp = March) are from each seed's `methods.csv`,
the Neutral cadence from `summary.csv`. Pelvis height, knee angle and the per-leg stomp come from our own scripts, not
from `evaluate.py`.

| seed | passed | failed checks | balanced_stride_acc | fall_rate | fd_neutral | fd_stomp | fd sum | Neutral cadence (steps/min) | March stomp L / R |
|---|---|---|---|---|---|---|---|---|---|
| s0 | yes |  | 1.000 | 0.094 | 8.4 | 12.9 | 21.3 | 88.9 | 0.89 / 0.99 |
| s1 | yes |  | 1.000 | 0.109 | 12.0 | 37.7 | 49.6 | 87.0 | 0.60 / 1.16 |
| s2 | no | 4 | 0.996 | 0.078 | 6.0 | 14.9 | 20.9 | 94.5 | 0.48 / 0.59 |
| s3 | no | 1,4 | 0.536 | 0.109 | 8.0 | 23.5 | 31.5 | 85.1 | 0.16 / 0.46 |
| s4 | no | 4 | 1.000 | 0.094 | 15.7 | 17.4 | 33.2 | 95.2 | 0.49 / 0.85 |
| s5 | yes |  | 1.000 | 0.094 | 7.9 | 28.3 | 36.2 | 100.8 | 0.84 / 0.98 |
| s6 | yes |  | 1.000 | 0.125 | 13.8 | 26.7 | 40.5 | 101.7 | 0.59 / 0.75 |
| s7 | yes |  | 1.000 | 0.094 | 6.8 | 57.9 | 64.7 | 95.2 | 0.93 / 1.29 |
| s8 | yes |  | 1.000 | 0.078 | 6.1 | 10.9 | 17.1 | 87.0 | 0.85 / 0.98 |
| s9 | no | 4 | 1.000 | 0.094 | 5.9 | 18.5 | 24.4 | 96.0 | 0.31 / 0.65 |
| s10 | no | 1,4 | 0.991 | 0.094 | 11.4 | 25.7 | 37.1 | 107.1 | 0.30 / 0.65 |
| s11 | no | 1,2,3 | 0.921 | 0.547 | 17.6 | 24.5 | 42.2 | 118.8 | 1.12 / 1.43 |
| s12 | no | 1,4 | 0.893 | 0.094 | 10.8 | 10.2 | 21.0 | 106.2 | 0.38 / 0.46 |
| s13 | yes |  | 1.000 | 0.125 | 12.5 | 17.2 | 29.7 | 95.2 | 0.61 / 0.65 |
| s14 | no | 1,4 | 0.501 | 0.125 | 10.6 | 42.3 | 52.9 | 101.7 | -0.24 / -0.05 |
| s15 | no | 4 | 0.999 | 0.109 | 8.6 | 9.9 | 18.5 | 101.7 | 0.19 / 0.64 |
| s16 | no | 4 | 0.995 | 0.109 | 6.0 | 21.9 | 27.8 | 96.8 | 0.47 / 0.72 |
| s17 | no | 4 | 1.000 | 0.141 | 4.4 | 10.4 | 14.8 | 88.9 | 0.24 / 0.92 |
| s18 | yes |  | 0.999 | 0.094 | 4.7 | 22.6 | 27.3 | 85.7 | 0.76 / 1.02 |
| s19 | no | 1,3,4 | 0.992 | 0.141 | 14.8 | 15.9 | 30.7 | 122.4 | 0.29 / 0.53 |
| s20 | no | 4 | 1.000 | 0.141 | 8.0 | 48.6 | 56.6 | 96.8 | 0.16 / 0.74 |
| s21 | yes |  | 1.000 | 0.109 | 10.2 | 22.4 | 32.6 | 102.6 | 0.81 / 1.10 |
| s22 | yes |  | 1.000 | 0.109 | 5.0 | 34.7 | 39.7 | 90.9 | 1.62 / 1.39 |
| s23 | no | 1,3,4 | 0.500 | 0.109 | 21.6 | 50.0 | 71.7 | 101.7 | 0.12 / 0.35 |
