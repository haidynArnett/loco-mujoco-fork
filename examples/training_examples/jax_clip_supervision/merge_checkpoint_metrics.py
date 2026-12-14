"""Join the per-chunk training_metrics.npz of a run_checkpoints.sh folder and summarize every checkpoint.

    python merge_checkpoint_metrics.py checkpoints/<date_time> [--last 50]

Writes <folder>/training_metrics_all.npz (all updates in order, plus 'chunk' and 'env_steps') and <folder>/summary.csv
(one row per checkpoint, over its chunk's last --last updates). The 'best' mark uses episode length only, a rule that
needs no style labels; check the candidates with h1_style_eval/code/rollout_eval.py before choosing.
"""
import argparse
import csv
import glob
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--last", type=int, default=50, help="updates at the end of each chunk to average")
    args = parser.parse_args()

    chunks = sorted(glob.glob(os.path.join(args.folder, "chunk_*", "training_metrics.npz")))
    if not chunks:
        raise SystemExit(f"no chunk_*/training_metrics.npz in {args.folder}")

    merged, rows, steps_done = {}, [], 0.0
    for c, path in enumerate(chunks, start=1):
        d = np.load(path)
        n = len(d["mean_episode_length"])
        # timestep counters restart with every chunk; count environment steps across chunks
        local = np.asarray(d["max_timestep"], dtype=np.float64)
        env_steps = steps_done + local
        steps_done = float(env_steps[-1])
        for k in d.files:
            merged.setdefault(k, []).append(np.asarray(d[k]))
        merged.setdefault("chunk", []).append(np.full(n, c, dtype=np.int32))
        merged.setdefault("env_steps", []).append(env_steps)

        w = slice(max(0, n - args.last), n)
        length = float(np.mean(d["mean_episode_length"][w]))
        ret = float(np.mean(d["mean_episode_return"][w]))
        gap = float(np.mean(d["discriminator_output_expert"][w] - d["discriminator_output_policy"][w]))
        speed = float(np.mean(d["mean_speed_reward"][w])) if "mean_speed_reward" in d.files else float("nan")
        rows.append(dict(chunk=c, env_steps_M=round(steps_done / 1e6, 1), ep_len=round(length, 1),
                         return_per_step=round(ret / max(length, 1e-9), 3), critic_gap=round(gap, 2),
                         speed_reward=round(speed, 2),
                         agent=os.path.relpath((glob.glob(os.path.join(os.path.dirname(path), "*_saved.pkl")) or [""])[0],
                                               args.folder)))

    np.savez(os.path.join(args.folder, "training_metrics_all.npz"),
             **{k: np.concatenate(v) for k, v in merged.items()})

    best = max(rows, key=lambda r: r["ep_len"])
    for r in rows:
        r["best_ep_len"] = r is best
    with open(os.path.join(args.folder, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'chunk':>5} {'steps(M)':>8} {'ep_len':>7} {'ret/step':>8} {'gap':>6} {'speed':>6}")
    for r in rows:
        print(f"{r['chunk']:5d} {r['env_steps_M']:8.1f} {r['ep_len']:7.1f} {r['return_per_step']:8.3f} "
              f"{r['critic_gap']:6.2f} {r['speed_reward']:6.2f}{'   <- longest episodes' if r['best_ep_len'] else ''}")
    print(f"\nwrote {os.path.join(args.folder, 'training_metrics_all.npz')} and summary.csv")


if __name__ == "__main__":
    main()
