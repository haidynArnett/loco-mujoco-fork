"""Build the --cond_file of rollout_eval.py for a language-conditioned agent from the frozen prompts.

    python -X utf8 code/make_lang_conds.py --agent LInfoGAILJax_saved.pkl --algo loco_mujoco.algorithms:LInfoGAILJax \
        --out runs/linfogail_conds.json

Each of the 16 prompts in prompts/text_eval.json (4 training templates and 4 held-out paraphrases per style) is
encoded with frozen CLIP, the same encoder the agents were trained with, and then turned into the agent's condition:
  * the agent stores a text mapper (config.experiment.clip_mapper, LInfoGAIL): CLIP -> text projection -> L2 norm ->
    attribute decoder = the standardized gait attributes the policy was trained on (same as jax_linfogail/eval.py)
  * otherwise (CLIPSupervisionJax, CLIPEncoderSupervisionJax): the raw CLIP vector, which the policy takes directly
Runs in the fork environment (JAX + the fork, plus OpenAI CLIP on CPU).
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "examples", "training_examples", "jax_linfogail"))
from style_conditions import encode_texts  # noqa: E402


def load_class(spec):
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, help="saved agent .pkl")
    ap.add_argument("--algo", required=True, help="module:Class, e.g. loco_mujoco.algorithms:LInfoGAILJax")
    ap.add_argument("--prompts", default=os.path.join(HERE, "..", "prompts", "text_eval.json"))
    ap.add_argument("--out", required=True, help="output cond_file .json")
    args = ap.parse_args()

    from omegaconf import OmegaConf
    agent_conf, _ = load_class(args.algo).load_agent(args.agent)
    exp = agent_conf.config.experiment
    style_dim = int(exp.style_dim)

    conditions = json.load(open(args.prompts, encoding="utf-8"))["conditions"]
    mapper = OmegaConf.to_container(exp.clip_mapper, resolve=True) if exp.get("clip_mapper", None) else None
    clip_model = (mapper or {}).get("clip_model", None) or exp.get("clip_model", "ViT-B/32")
    features = encode_texts([c["text"] for c in conditions], model_name=clip_model)

    if mapper is not None:
        text_w = np.asarray(mapper["text_projection_weight"], dtype=np.float32)
        text_b = np.asarray(mapper["text_projection_bias"], dtype=np.float32)
        attr_w = np.asarray(mapper["attribute_decoder_weight"], dtype=np.float32)
        attr_b = np.asarray(mapper["attribute_decoder_bias"], dtype=np.float32)
        projected = features @ text_w.T + text_b
        projected /= np.maximum(np.linalg.norm(projected, axis=-1, keepdims=True), 1e-8)
        vectors = projected @ attr_w.T + attr_b
        how = f"CLIP {clip_model} -> the agent's text mapper -> {vectors.shape[1]} standardized attributes"
    else:
        vectors = features
        how = f"raw CLIP {clip_model} embedding ({vectors.shape[1]} dims)"
    if vectors.shape[1] != style_dim:
        raise SystemExit(f"condition width {vectors.shape[1]} != the agent's style_dim {style_dim}")

    out = [dict(c, vector=[float(x) for x in v]) for c, v in zip(conditions, vectors)]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"conditions": out}, f)
    print(f"[conds] {len(out)} prompts, {how} -> {args.out}")
    if mapper is not None:
        cols = mapper.get("attribute_columns", [])
        for c, v in zip(out, vectors):
            print(f"  {c['name']:11s} {c['target_style']:7s} " + " ".join(f"{x:+.2f}" for x in v[:len(cols) or None]))


if __name__ == "__main__":
    main()
