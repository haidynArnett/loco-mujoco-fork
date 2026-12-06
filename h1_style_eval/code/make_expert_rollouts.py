"""Pack the expert clips into the rollout file contract, so the expert is evaluated exactly like a policy.

Conditions: 'neutral' (clip 0) and 'stomp' (clip 1, March); method 'expert', seed 0, train_seed 0, d = 0 (no
condition vector).
Episodes: E non-overlapping windows of --window-s seconds from the start of each clip (5 x 20 s for both clips).
Each window's root x/y is shifted to start at (0, 0), as the environment does at reset. No falls: absorbing False,
alive True.
Deviation from the contract: the windows of the two conditions start at different places, so 'start_clip' and
'start_frame' are -1 and the real starts are in the extra fields start_clip_k / start_frame_k (K, E).

Usage: python make_expert_rollouts.py [--traj h1_neutral_march_100hz.npz] [--window-s 20] [--out FILE.npz]
"""
import argparse
import os

import numpy as np

import gait_metrics as gm
import rollout_io

DEFAULT_TRAJ = os.path.join(gm.DATA, 'data', 'h1_neutral_march_100hz.npz')
DEFAULT_OUT = os.path.join(gm.REFERENCE_DIR, 'expert_rollouts_20s.npz')
CLIP_STYLE = ('neutral', 'stomp')        # clip 0 = Neutral, clip 1 = March


def load_clips(path=DEFAULT_TRAJ):
    """[(qpos (T,26), qvel (T,25)), ...] per clip and the frame rate, from a LocoMuJoCo Trajectory.save file."""
    z = np.load(path, allow_pickle=False)
    Q, V = np.asarray(z['qpos'], float), np.asarray(z['qvel'], float)
    sp = np.asarray(z['split_points']).astype(int)
    return [(Q[a:b], V[a:b]) for a, b in zip(sp[:-1], sp[1:])], float(z['frequency'])


def zero_root_xy(Q):
    Q = np.array(Q, float)
    Q[:, :2] -= Q[0, :2]
    return Q


def windows(clip_q, clip_v, n_frames, n_windows):
    """First n_windows non-overlapping windows of n_frames; returns qpos (T,E,26), qvel (T,E,25), starts (E,)."""
    starts = np.arange(n_windows) * n_frames
    Q = np.stack([zero_root_xy(clip_q[s:s + n_frames]) for s in starts], axis=1)
    V = np.stack([clip_v[s:s + n_frames] for s in starts], axis=1)
    return Q, V, starts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--traj', default=DEFAULT_TRAJ)
    ap.add_argument('--window-s', type=float, default=20.0)
    ap.add_argument('--out', default=DEFAULT_OUT)
    a = ap.parse_args()
    clips, fps = load_clips(a.traj)
    T = int(round(a.window_s * fps))
    E = min(len(q) // T for q, _ in clips)
    if E < 1:
        raise SystemExit(f'clips shorter than {a.window_s} s')
    Qs, Vs, starts = [], [], []
    for q, v in clips:
        Q, V, s = windows(q, v, T, E)
        Qs.append(Q); Vs.append(V); starts.append(s)
    K = len(clips)
    rollout_io.save_rollout(
        a.out,
        qpos=np.stack(Qs), qvel=np.stack(Vs),
        absorbing=np.zeros((K, T, E), bool), alive=np.ones((K, T, E), bool), env_done=np.zeros((K, T, E), bool),
        cond=np.zeros((K, T, 0), np.float32), cond_names=list(CLIP_STYLE[:K]), target_style=list(CLIP_STYLE[:K]),
        switch_step=np.full(K, -1), alpha=np.full(K, np.nan), text=[''] * K,
        start_clip=np.full(E, -1), start_frame=np.full(E, -1),
        start_clip_k=np.repeat(np.arange(K)[:, None], E, axis=1), start_frame_k=np.stack(starts),
        fps=fps, method='expert', seed=0, train_seed=0, agent_path='', traj_path=os.path.basename(a.traj))
    print(f'wrote {a.out}: K={K} conditions {list(CLIP_STYLE[:K])}, E={E} windows of {a.window_s:g} s '
          f'(T={T} frames at {fps:g} Hz); window starts (frames) {[s.tolist() for s in starts]}')


if __name__ == '__main__':
    main()
