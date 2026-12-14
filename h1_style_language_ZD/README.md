# Language-conditioned InfoGAIL

One number `z` replaces the InfoGAIL code: -1 = Neutral, +1 = March, in between a mix. A sentence is turned into `z`, and
the policy walks it. Training uses the style label of each clip (InfoGAIL K does not). A leg reward says how far the legs
swing and bend for each `z`; arms and trunk stay in the range of the clips. All options are in `conf_lang.yaml`.

| Path | What it is |
|---|---|
| `text_head.py` | Sentences → condition file for `rollout_eval.py`; training of the text head. |
| `text_head.npz`, `train_sentences.json` | The trained head and its 1234 sentences (written by a language model; level 0 = normal walk … 4 = full march). |
| `results/LANG_s13/` | The best of the ten test seeds: model, config, scores and a video. `seeds.md` lists all ten. |
| `../examples/training_examples/jax_infogail/conf_lang.yaml` | Training config: `conf_K.yaml` plus the `style_*` options. |
| `../loco_mujoco/algorithms/infogail_jax.py` | The method (`style_latent`, `style_*`). Without `style_latent` it is InfoGAIL as before. |

## Commands

```bash
# train, 100 million steps (start in the repo root)
cd examples/training_examples/jax_infogail
python experiment.py --config-name conf_lang                             # seed s13 (default)
python experiment.py --config-name conf_lang experiment.seed_offset=160  # seed s16 (seed sN: seed_offset 10*N)

# sentence encoder, once: 91 MB, Apache-2.0, keep it outside the repo
ENC=~/minilm; mkdir -p $ENC
URL=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
curl -L $URL/onnx/model.onnx -o $ENC/model.onnx; curl -L $URL/vocab.txt -o $ENC/vocab.txt
pip install onnxruntime

# walk some sentences (start in the repo root; recorder and scores: h1_style_eval/README.md)
cd h1_style_language_ZD
AGENT=$PWD/results/LANG_s13/training_output/InfoGAILJax_saved.pkl
python text_head.py $ENC conds ../h1_style_eval/runs/conds.json "walk normally" "lift your knees a bit" "march like a soldier on parade"
cd ../h1_style_eval
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed 13 --seed 0 --cond_file runs/conds.json --method LANG --out runs/lang.npz
```

- The text head belongs to policies trained with `conf_lang.yaml` as it is. After a change of its values, fit the head again
  with another `--shift` (now 0.4; more when the policy walks less of the march than `z` asks for).
- `z` outside [-1, 1] was never trained.
- GPU training is not exactly repeatable: a new run of s13 gives a similar policy, not the same file as in `results/`.
