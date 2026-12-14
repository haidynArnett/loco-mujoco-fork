"""Sentence -> z for the language-conditioned InfoGAIL (conf_lang.yaml): z = -1 is Neutral, z = +1 is March.

A frozen sentence encoder (all-MiniLM-L6-v2, ONNX) gives the unit vector e of a sentence; z = tanh(w.e + b).
  fit    trains w and b on train_sentences.json with the InfoNCE loss on the two styles (level 0 = walk normally ...
         4 = march as hard as you can; target share of March = level / 4) and adds --shift to b. The shift corrects for
         policies that walk a little less of the march than z asks for.
  conds  writes a condition file for h1_style_eval/code/rollout_eval.py

usage: python text_head.py ENCODER_DIR conds OUT.json "walk normally" "lift your knees a bit"
       python text_head.py ENCODER_DIR conds OUT.json --prompts ../h1_style_eval/prompts/text_eval.json
       python text_head.py ENCODER_DIR fit OUT.npz --shift 0.4
ENCODER_DIR holds model.onnx and vocab.txt (README.md says where they come from). Needs numpy and onnxruntime.
"""
import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHA256 = {"model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
          "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"}


class Encoder:
    """all-MiniLM-L6-v2: BERT uncased WordPiece tokens, mean over the token vectors, unit length"""

    def __init__(self, folder):
        import onnxruntime
        for name, sha in SHA256.items():
            assert hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest() == sha, f"{name} is not the file of the README"
        words = (Path(folder) / "vocab.txt").read_bytes().decode("utf-8").rstrip("\n").split("\n")
        self.vocab = {w: i for i, w in enumerate(words)}
        self.net = onnxruntime.InferenceSession(str(Path(folder) / "model.onnx"), providers=["CPUExecutionProvider"])

    def tokens(self, text):
        text = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")
        is_punct = lambda c: unicodedata.category(c)[0] == "P" or c in "$+<=>^`|~"
        words = "".join(f" {c} " if is_punct(c) else c for c in text).split()
        out = []
        for word in words:
            i, pieces = 0, []
            while i < len(word):          # the longest piece of the vocabulary first
                j = len(word)
                while j > i and ("##" if i else "") + word[i:j] not in self.vocab:
                    j -= 1
                if j == i:
                    pieces = ["[UNK]"]
                    break
                pieces.append(("##" if i else "") + word[i:j])
                i = j
            out += pieces
        return ["[CLS]", *out, "[SEP]"]

    def __call__(self, text):
        ids = np.array([[self.vocab[t] for t in self.tokens(text)]], np.int64)
        feed = dict(input_ids=ids, attention_mask=np.ones_like(ids), token_type_ids=np.zeros_like(ids))
        e = self.net.run(None, {i.name: feed[i.name] for i in self.net.get_inputs()})[0][0].mean(0).astype(float)
        return e / np.linalg.norm(e)


def fit(E, t, lam=1e-4):
    """Minimises -t log m - (1 - t) log(1 - m), m = sigmoid(2 (E w + b)), every level with the same weight, plus lam/2 |w|^2 (Newton steps)."""
    levels = np.unique(t)
    weight = sum((t == v) / (t == v).sum() for v in levels) / len(levels)
    X, reg, x = np.c_[E, np.ones(len(E))], np.r_[np.full(E.shape[1], lam), 0.0], np.zeros(E.shape[1] + 1)
    loss = lambda x: np.sum(weight * (np.logaddexp(0, 2 * X @ x) - 2 * t * (X @ x))) + 0.5 * np.sum(reg * x * x)
    for _ in range(100):
        m = 1 / (1 + np.exp(-2 * (X @ x)))
        grad = X.T @ (weight * 2 * (m - t)) + reg * x
        if np.abs(grad).max() < 1e-10:
            break
        step = np.linalg.solve((X * (weight * 4 * m * (1 - m))[:, None]).T @ X + np.diag(reg + 1e-12), grad)
        size = 1.0
        while loss(x - size * step) > loss(x) and size > 1e-8:
            size /= 2
        x = x - size * step
    return x[:-1], x[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("encoder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("conds")
    c.add_argument("out")
    c.add_argument("sentences", nargs="*")
    c.add_argument("--prompts", help="a file with conditions (name, text, target_style, group) instead of sentences")
    c.add_argument("--head", default=HERE / "text_head.npz")
    f = sub.add_parser("fit")
    f.add_argument("out")
    f.add_argument("--shift", type=float, default=0.0)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    encode = Encoder(a.encoder)
    if a.cmd == "fit":
        rows = json.loads((HERE / "train_sentences.json").read_text(encoding="utf-8"))
        w, b = fit(np.array([encode(r["text"]) for r in rows]), np.array([r["level"] / 4 for r in rows]))
        with open(a.out, "xb") as file:
            np.savez(file, w=w, b=b + a.shift, shift=a.shift)
        print(f"{len(rows)} sentences -> {a.out}")
        return
    head = np.load(a.head)
    rows = json.loads(Path(a.prompts).read_text(encoding="utf-8"))["conditions"] if a.prompts else \
        [dict(name=f"s{i}", text=s, target_style="unknown", group="text") for i, s in enumerate(a.sentences)]
    for r in rows:
        r["vector"] = [float(np.tanh(encode(r["text"]) @ head["w"] + head["b"]))]
        print(f'{r["name"]:12s} z {r["vector"][0]:+.2f}  {r["text"]}')
    with open(a.out, "x", encoding="utf-8") as file:
        json.dump(dict(conditions=rows), file, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
