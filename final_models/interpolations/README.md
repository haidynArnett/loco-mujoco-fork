# Walking-to-marching interpolation

Rollouts use 16 aligned initial states for 20 seconds at 100 Hz. Five conditions were recorded at alpha = 0, 0.25, 0.50, 0.75, and 1. Alpha 0 is the walking endpoint; alpha 1 is the marching endpoint. The PNG filmstrips show the three interior conditions for one typical surviving episode per model, sampled at 2, 4, 6, and 8 seconds.

## Conditions

- **InfoGAIL:** code1 = neutral/walking `[0, 1]`; code0 = stomp/marching `[1, 0]`. The interior conditions linearly mix these one-hot code vectors: alpha 0.25 = `[0.25, 0.75]`, alpha 0.50 = `[0.50, 0.50]`, alpha 0.75 = `[0.75, 0.25]`. These mixed vectors are outside the discrete one-hot codes used in training, so the interior results are out-of-distribution probes.
- **LInfoGAIL:** walking language was **“walk normally”**; marching language was **“march with high knees”**. The saved endpoint condition vectors were linearly interpolated: `condition(alpha) = (1-alpha) * walk_normally + alpha * march_with_high_knees`. See [language_conditions.json](language_conditions.json) for the exact vectors.

There is no unique exact prompt for an interpolated attribute vector. [linfogail_language_glosses.json](linfogail_language_glosses.json) gives human-readable glosses based on each mixed vector's decoded gait attributes. Encoding those glosses as prompts is not guaranteed to reproduce the vectors.

## Files

- [InfoGAIL intermediate rollouts](infogail_intermediates.png)
- [LInfoGAIL intermediate rollouts](linfogail_intermediates.png)
- [InfoGAIL intermediate rollout video](infogail_intermediates.mp4)
- [LInfoGAIL intermediate rollout video](linfogail_intermediates.mp4)
- [InfoGAIL walking vs. marching](infogail_walk_vs_march.mp4)
- [LInfoGAIL walking vs. marching](linfogail_walk_vs_march.mp4)
- [InfoGAIL full interpolation, walking through marching](infogail_full_interpolation.mp4)
- [LInfoGAIL full interpolation, walking through marching](linfogail_full_interpolation.mp4)
- [InfoGAIL rollout data](infogail_interpolation.npz) and [metrics report](infogail_metrics/report.md)
- [LInfoGAIL rollout data](linfogail_interpolation.npz) and [metrics report](linfogail_metrics/report.md)
- [InfoGAIL code mapping](infogail_code_map.json)

## Results

The median stomp score moved monotonically toward marching for InfoGAIL at the five tested alphas (Spearman rho 1.00): -0.20, -0.14, -0.07, 0.67, 1.21. Its fall rate was 1/16 at every alpha. This indicates a smooth style shift in this sweep, with most of the measured change between alpha 0.50 and 0.75.

LInfoGAIL's median stomp scores were -0.28, -0.30, -0.35, -0.21, and 0.50 (rho 0.60). Thus the middle conditions remained walk-like and the clearest shift appeared at the marching endpoint. Fall counts at those alphas were 1/16, 2/16, 5/16, 2/16, and 1/16. Both reports contain the broader gait metrics and bootstrap intervals.

The screenshots are visual examples, not additional evaluation episodes. The representative episode is selected as closest to the per-condition median stomp score among episodes surviving the shown window.
