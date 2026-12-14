# All seeds

Ten new seeds (`seed_offset` = 10 × N) of the final method, trained after all settings were fixed; the four checks are those of
`h1_style_eval/results/K_s8/seeds_24.md`. `asked - walked`: mean distance over 11 values of `z` between the share of March that `z` asks for
and the median stomp score. `falls, worst z`: the same 11 values, 32 episodes of 20 s each (training episodes last 10 s).
`speed ratio`: March command over Neutral command.
`score` (smaller is better): the number the settings were chosen with, fixed before these seeds were trained: distance from the asked
March after removing its mean shift + 0.25 × the shift + 0.5 × |speed ratio − 1| + 0.5 × the falls above 0.125 at the worst `z` + 0.1 per
failed check + 0.005 × (fd_neutral + fd_stomp). s13 is the best of the ten; the results in the report are over all ten seeds.

| seed | passed | fall_rate | fd_neutral | fd_stomp | March stomp L / R | asked - walked | falls, worst z | speed ratio | score |
|---|---|---|---|---|---|---|---|---|---|
| s13 | yes | 0.109 | 3.6 | 6.1 | 0.61 / 0.85 | 0.13 | 0.12 | 0.97 | 0.132 |
| s14 | yes | 0.109 | 4.2 | 5.0 | 0.73 / 1.07 | 0.08 | 1.00 | 1.01 | 0.571 |
| s15 | yes | 0.141 | 8.9 | 11.5 | 0.57 / 0.55 | 0.27 | 0.16 | 1.05 | 0.278 |
| s16 | yes | 0.109 | 7.0 | 7.9 | 0.83 / 1.32 | 0.16 | 0.16 | 1.03 | 0.256 |
| s17 | yes | 0.109 | 3.6 | 5.2 | 0.67 / 0.94 | 0.15 | 0.12 | 1.01 | 0.137 |
| s18 | yes | 0.078 | 4.3 | 6.8 | 0.92 / 0.85 | 0.27 | 0.12 | 1.03 | 0.259 |
| s19 | yes | 0.078 | 6.7 | 11.2 | 0.55 / 1.11 | 0.23 | 0.09 | 1.07 | 0.298 |
| s20 | yes | 0.078 | 8.9 | 6.6 | 0.93 / 1.15 | 0.13 | 0.12 | 1.06 | 0.251 |
| s21 | yes | 0.125 | 5.9 | 4.8 | 0.70 / 1.03 | 0.22 | 0.12 | 1.03 | 0.268 |
| s22 | yes | 0.141 | 4.3 | 12.1 | 0.97 / 1.28 | 0.19 | 0.16 | 1.12 | 0.352 |
