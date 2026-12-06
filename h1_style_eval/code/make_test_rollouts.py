"""Synthetic rollout files built from the expert clips, to test the evaluator (used by run_tests.py).

stress.npz        clean Neutral / March, Neutral legs + March arms, time-scaled clips (0.8x, 1.2x playback),
                  1-3 deg white joint noise
interp.npz        two alpha sweeps 0..1 (step 0.1): 'smooth' (Neutral with swing-phase knee and hip flexion raised
                  by alpha x (28, 24) deg) and 'step' (Neutral below alpha 0.5, March from 0.5); one injected fall
switch.npz        command switch at 10 s: Neutral then March, March then Neutral (motion switches at the first left
                  touch-down after the command, root aligned at the stance foot), and Neutral then March with the
                  motion switching 2 s late
edge_*.npz        every episode falls within 1 s; unconditioned K=1, d=0 policy; NaN frames;
                  unnamed codes (InfoGAIL-like) with a separate calibration file, plus a code sweep (alpha 0, 0.5, 1)
                  and two code switches whose labels must come from the code map (one is labelled wrongly on
                  purpose: code0 walks March); text conditions (two training
                  templates, two held-out paraphrases of prompts/text_eval.json with the March one walked Neutral,
                  one text in neither list)
The code files name their (imaginary) agent like rollout_eval.py does: agent_path = the pkl's file name and
agent_sha1 = SYNTH_AGENT_SHA1, a stand-in hash (no pkl exists).
Usage: python make_test_rollouts.py [OUT_DIR]
"""
import hashlib
import json
import os
import sys

import numpy as np

import gait_metrics as gm
import rollout_io
from make_expert_rollouts import DEFAULT_TRAJ, load_clips, zero_root_xy

FPS = 100.0
T = 2000
SYNTH_AGENT = 'InfoGAILJax_saved.pkl'
SYNTH_AGENT_SHA1 = hashlib.sha1(b'make_test_rollouts.py: infogail_like, training seed 3').hexdigest()
ARM = [gm.QI[j] for j in ('l_arm_shy', 'l_arm_shx', 'l_arm_shz', 'left_elbow', 'r_arm_shy', 'r_arm_shx', 'r_arm_shz',
                          'right_elbow')]
LEG = dict(l=(gm.QI['knee_angle_l'], gm.QI['hip_flexion_l']), r=(gm.QI['knee_angle_r'], gm.QI['hip_flexion_r']))


# ----------------------------------------------------------------------------- building blocks
def win(q, start, n=T):
    return zero_root_xy(q[start:start + n])


def time_scaled(q, start, rate, n=T):
    """Playback at `rate` x real time: frame i shows source time start + rate * i (linear interpolation,
    normalised quaternion)."""
    s = start + rate * np.arange(n)
    i0 = np.floor(s).astype(int)
    f = (s - i0)[:, None]
    out = (1 - f) * q[i0] + f * q[np.minimum(i0 + 1, len(q) - 1)]
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return zero_root_xy(out)


def joint_noise(Q, deg, rng):
    Q = Q.copy()
    Q[:, 7:] += np.radians(deg) * rng.standard_normal(Q[:, 7:].shape)
    return Q


def swing_boost(Q, stance, alpha, dk=28.0, dh=24.0):
    """Raise knee flexion by alpha*dk and hip flexion by alpha*dh deg during swing (sin^2 profile over each swing
    run, zero in stance), so the stance feet are unchanged."""
    Q = Q.copy()
    for k, side in enumerate(('l', 'r')):
        w = np.zeros(len(Q))
        for a, b in gm.runs(~stance[:, k]):
            ph = (np.arange(a, b + 1) - a + 0.5) / (b - a + 1)
            w[a:b + 1] = np.sin(np.pi * ph) ** 2
        ki, hi = LEG[side]
        Q[:, ki] += alpha * np.radians(dk) * w
        Q[:, hi] -= alpha * np.radians(dh) * w
    return Q


def yaw(q):
    w, x, y, z = q[..., 3], q[..., 4], q[..., 5], q[..., 6]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def left_sole_xy(Q):
    P, R = gm.ankle_frames(Q)
    return (P[:, 0] + R[:, 0] @ gm.SOLE)[:, :2]


def rotate_about_z(Q, dyaw, pivot_src, pivot_dst):
    """Rotate a motion about the vertical axis by dyaw and move pivot_src (xy) to pivot_dst."""
    Q = Q.copy()
    c, s = np.cos(dyaw), np.sin(dyaw)
    xy = Q[:, :2] - pivot_src
    Q[:, 0], Q[:, 1] = c * xy[:, 0] - s * xy[:, 1] + pivot_dst[0], s * xy[:, 0] + c * xy[:, 1] + pivot_dst[1]
    cz, sz = np.cos(dyaw / 2), np.sin(dyaw / 2)
    w, x, y, z = Q[:, 3].copy(), Q[:, 4].copy(), Q[:, 5].copy(), Q[:, 6].copy()
    Q[:, 3], Q[:, 4], Q[:, 5], Q[:, 6] = cz * w - sz * z, cz * x - sz * y, cz * y + sz * x, cz * z + sz * w
    return Q


def left_touchdowns(G, q):
    st = G.analyze(q, FPS).stance[:, 0]
    return np.array([a for a, b in gm.runs(st) if a > 0])


def splice(qa, a0, j, qb, b0, n=T):
    """Frames [0, j) of clip a from a0, then clip b from its frame b0, rotated and shifted so that the left sole
    (in stance at both junction frames) and the heading line up."""
    A = qa[a0:a0 + j].copy()
    Bseg = qb[b0:b0 + n - j].copy()
    pa = left_sole_xy(qa[a0 + j - 1:a0 + j + 1])[1]           # left sole of clip a at its junction frame
    pb = left_sole_xy(Bseg[:1])[0]
    dy = yaw(qa[a0 + j]) - yaw(Bseg[0])
    Bseg = rotate_about_z(Bseg, dy, pb, pa)
    return zero_root_xy(np.concatenate([A, Bseg]))


def fields(Qs, names, targets, *, method, seed=0, train_seed=0, cond=None, switch_step=None, alpha=None, text=None,
           absorbing=None, alive=None, interp_group=None, starts=None, agent_path='', agent_sha1=None):
    K, E = len(Qs), Qs[0].shape[1]
    qpos = np.stack(Qs)                                        # (K, T, E, 26)
    return dict(qpos=qpos, qvel=np.zeros(qpos.shape[:3] + (25,), np.float32),
                absorbing=np.zeros(qpos.shape[:3], bool) if absorbing is None else absorbing,
                alive=np.ones(qpos.shape[:3], bool) if alive is None else alive,
                cond=np.zeros((K, T, 0), np.float32) if cond is None else cond,
                cond_names=names, target_style=targets,
                switch_step=np.full(K, -1) if switch_step is None else np.asarray(switch_step),
                alpha=np.full(K, np.nan) if alpha is None else np.asarray(alpha, float),
                text=[''] * K if text is None else text,
                interp_group=interp_group,
                start_clip=np.full(E, -1), start_frame=np.full(E, -1) if starts is None else starts,
                fps=FPS, method=method, seed=seed, train_seed=train_seed, agent_path=agent_path,
                agent_sha1=agent_sha1, traj_path=os.path.basename(DEFAULT_TRAJ))


# ----------------------------------------------------------------------------- files
def build_all(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    G = gm.GaitAnalyzer()
    (qn, _), (qm, _) = load_clips()[0]
    rng = np.random.default_rng(0)
    paths = {}

    # --- stress (E = 4 windows starting at 0, 20, 40, 60 s; 1.2x playback reads up to 84 s)
    E = 4
    st = [e * T for e in range(E)]
    N = [win(qn, s) for s in st]
    M = [win(qm, s) for s in st]
    conds = [('neutral', 'neutral', N), ('stomp', 'stomp', M)]
    arms = []
    for a, b in zip(N, M):
        x = a.copy()
        x[:, ARM] = b[:, ARM]
        arms.append(x)
    conds.append(('neutral_legs_march_arms', 'stomp', arms))
    for rate in (0.8, 1.2):
        conds.append((f'neutral_x{rate:g}', 'neutral', [time_scaled(qn, s, rate) for s in st]))
        conds.append((f'stomp_x{rate:g}', 'stomp', [time_scaled(qm, s, rate) for s in st]))
    for deg in (1, 2, 3):
        conds.append((f'neutral_noise{deg}deg', 'neutral', [joint_noise(x, deg, rng) for x in N]))
        conds.append((f'stomp_noise{deg}deg', 'stomp', [joint_noise(x, deg, rng) for x in M]))
    Qs = [np.stack(c[2], axis=1) for c in conds]
    paths['stress'] = rollout_io.save_rollout(os.path.join(out_dir, 'stress.npz'), **fields(
        Qs, [c[0] for c in conds], [c[1] for c in conds], method='expert_stress', starts=np.array(st)))

    # --- interpolation: 'smooth' and 'step' sweeps, alpha 0..1 step 0.1, one fall injected at alpha 0.7
    alphas = np.round(np.linspace(0, 1, 11), 2)
    stN = [G.analyze(x, FPS).stance for x in N]
    names, targets, Qs, groups, al = [], [], [], [], []
    for grp in ('smooth', 'step'):
        for a in alphas:
            if grp == 'smooth':
                eps = [swing_boost(x, s, a) for x, s in zip(N, stN)]
            else:
                eps = N if a < 0.5 else M
            names.append(f'{grp}_a{a:.1f}')
            targets.append('neutral' if a == 0 else 'stomp' if a == 1 else 'unknown')
            Qs.append(np.stack(eps, axis=1)); groups.append(grp); al.append(a)
    K = len(Qs)
    absorbing, alive = np.zeros((K, T, E), bool), np.ones((K, T, E), bool)
    kf = names.index('smooth_a0.7')
    absorbing[kf, 1200:, 0] = True
    alive[kf, 1200:, 0] = False
    Qs[kf][1200:, 0, 2] = np.linspace(Qs[kf][1199, 0, 2], 0.3, T - 1200)      # pelvis drops after the fall
    cond = np.stack([np.repeat(np.array([[1 - a, a]], np.float32), T, axis=0) for a in al])
    paths['interp'] = rollout_io.save_rollout(os.path.join(out_dir, 'interp.npz'), **fields(
        Qs, names, targets, method='synthetic', cond=cond, alpha=al, interp_group=groups, absorbing=absorbing,
        alive=alive, starts=np.array(st)))

    # --- switching at 10 s
    tdN, tdM = left_touchdowns(G, qn), left_touchdowns(G, qm)
    sw = 1000

    def switch_eps(qa, tda, qb, tdb, motion_at):
        eps = []
        for s in st:
            j = int(tda[tda >= s + motion_at][0] - s)                   # first left touch-down after motion_at
            b0 = int(tdb[tdb >= s + j][0])
            eps.append(splice(qa, s, j, qb, b0))
        return np.stack(eps, axis=1)
    sconds = [('neutral_to_march', 'neutral>stomp', switch_eps(qn, tdN, qm, tdM, sw)),
              ('march_to_neutral', 'stomp>neutral', switch_eps(qm, tdM, qn, tdN, sw)),
              ('neutral_to_march_2s_late', 'neutral>stomp', switch_eps(qn, tdN, qm, tdM, sw + 200))]
    cond = np.zeros((3, T, 2), np.float32)
    for k, (_, t, _) in enumerate(sconds):
        a, b = (np.array([1, 0]), np.array([0, 1])) if t == 'neutral>stomp' else (np.array([0, 1]), np.array([1, 0]))
        cond[k, :sw], cond[k, sw:] = a, b
    paths['switch'] = rollout_io.save_rollout(os.path.join(out_dir, 'switch.npz'), **fields(
        [c[2] for c in sconds], [c[0] for c in sconds], [c[1] for c in sconds], method='synthetic', cond=cond,
        switch_step=[sw] * 3, starts=np.array(st)))

    # --- edge: every episode falls within 1 s (data after the fall is garbage and must be ignored)
    E5 = 5
    st5 = [e * T for e in range(E5)]
    Q2 = [np.stack([win(qn, s) for s in st5], axis=1), np.stack([win(qm, s) for s in st5], axis=1)]
    absorbing, alive = np.zeros((2, T, E5), bool), np.ones((2, T, E5), bool)
    for k in range(2):
        for e in range(E5):
            f = int(rng.integers(30, 100))
            absorbing[k, f:, e] = True
            alive[k, f:, e] = False
            Q2[k][f:, e, 2] = 0.4
            Q2[k][f:, e, 7:] = rng.uniform(-2, 2, (T - f, 19))
    paths['edge_all_fall'] = rollout_io.save_rollout(os.path.join(out_dir, 'edge_all_fall_1s.npz'), **fields(
        Q2, ['neutral', 'stomp'], ['neutral', 'stomp'], method='falls_within_1s', absorbing=absorbing, alive=alive,
        starts=np.array(st5)))

    # --- edge: unconditioned policy, K = 1, d = 0 (walks Neutral)
    paths['edge_gail_like'] = rollout_io.save_rollout(os.path.join(out_dir, 'edge_gail_like.npz'), **fields(
        [np.stack([win(qn, s) for s in st5], axis=1)], ['no-condition'], ['unknown'], method='gail_like',
        starts=np.array(st5)))

    # --- edge: NaN frames
    Q2 = [np.stack([win(qn, s) for s in st5], axis=1), np.stack([win(qm, s) for s in st5], axis=1)]
    absorbing, alive = np.zeros((2, T, E5), bool), np.ones((2, T, E5), bool)
    Q2[0][1500:, 0, :] = np.nan                    # blow-up at 15 s, producer still says alive
    Q2[0][800, 1, :] = np.nan                      # a single NaN frame at 8 s
    absorbing[0, 1200:, 2] = True                  # a real fall at 12 s, NaN only after it (ignored)
    alive[0, 1200:, 2] = False
    Q2[0][1300:, 2, :] = np.nan
    Q2[1][500, 0, 10] = np.nan                     # one joint NaN at 5 s
    paths['edge_nan'] = rollout_io.save_rollout(os.path.join(out_dir, 'edge_nan_frames.npz'), **fields(
        Q2, ['neutral', 'stomp'], ['neutral', 'stomp'], method='nan_frames', absorbing=absorbing, alive=alive,
        starts=np.array(st5)))

    # --- edge: unnamed codes (code0 walks March, code1 walks Neutral), test run and a separate calibration run
    for tag, idx, rseed in (('test', [0, 1, 2], 0), ('calib', [3, 4], 1000)):
        Qc = [np.stack([win(qm, st5[i]) for i in idx], axis=1), np.stack([win(qn, st5[i]) for i in idx], axis=1)]
        cond = np.stack([np.repeat(np.eye(2, dtype=np.float32)[c][None], T, axis=0) for c in range(2)])
        paths[f'edge_codes_{tag}'] = rollout_io.save_rollout(
            os.path.join(out_dir, f'edge_codes_{tag}.npz'), **fields(
                Qc, ['code0', 'code1'], ['unknown', 'unknown'], method='infogail_like', seed=rseed, train_seed=3,
                cond=cond,
                starts=np.array([st5[i] for i in idx]), agent_path=SYNTH_AGENT, agent_sha1=SYNTH_AGENT_SHA1))

    # --- edge: the same unnamed codes as a sweep and as switches (code0 = [1, 0] walks March, code1 = [0, 1] Neutral)
    e0, e1 = np.array([1, 0], np.float32), np.array([0, 1], np.float32)
    cc = [np.repeat(e0[None], T, 0), np.repeat(0.5 * (e0 + e1)[None], T, 0), np.repeat(e1[None], T, 0),
          np.concatenate([np.repeat(e0[None], sw, 0), np.repeat(e1[None], T - sw, 0)]),
          np.concatenate([np.repeat(e1[None], sw, 0), np.repeat(e0[None], T - sw, 0)])]
    paths['edge_codes_sweep_switch'] = rollout_io.save_rollout(
        os.path.join(out_dir, 'edge_codes_sweep_switch.npz'), **fields(
            [np.stack(M, axis=1), np.stack([swing_boost(x, s_, 0.5) for x, s_ in zip(N, stN)], axis=1),
             np.stack(N, axis=1), switch_eps(qm, tdM, qn, tdN, sw), switch_eps(qn, tdN, qm, tdM, sw)],
            ['alpha=0.00 code0>code1', 'alpha=0.50 code0>code1', 'alpha=1.00 code0>code1', 'switch code0>code1',
             'switch code1>code0'], ['unknown', 'unknown', 'unknown', 'neutral>stomp', 'unknown'],
            method='infogail_like', seed=0, train_seed=3, cond=np.stack(cc), alpha=[0.0, 0.5, 1.0, np.nan, np.nan],
            interp_group=['code0>code1'] * 3 + [''] * 2, switch_step=[-1, -1, -1, sw, sw], starts=np.array(st),
            agent_path=SYNTH_AGENT, agent_sha1=SYNTH_AGENT_SHA1))

    # --- edge: text conditions for M6 (the March paraphrase is walked Neutral: no generalisation)
    held = {'neutral': 'just walk the way you usually do',
            'stomp': 'raise each upper leg toward hip level with every step, like a soldier on parade'}
    prompts = os.path.join(gm.EVAL_ROOT, 'prompts', 'text_eval.json')
    if os.path.exists(prompts):
        with open(prompts, encoding='utf-8') as f:
            held.update({s: v[0]['text'] for s, v in json.load(f).get('heldout_paraphrases', {}).items() if v})
    tconds = [('walk normally', 'neutral', qn), ('march with high knees', 'stomp', qm), (held['neutral'], 'neutral', qn),
              (held['stomp'], 'stomp', qn), ('skip along merrily', 'neutral', qn)]
    vec = rng.normal(size=(len(tconds), 8)).astype(np.float32)
    paths['edge_text'] = rollout_io.save_rollout(os.path.join(out_dir, 'edge_text.npz'), **fields(
        [np.stack([win(q, s) for s in st5], axis=1) for _, _, q in tconds], [f'text{i}' for i in range(len(tconds))],
        [t for _, t, _ in tconds], method='text_like', cond=np.repeat(vec[:, None], T, axis=1),
        text=[x for x, _, _ in tconds], starts=np.array(st5)))
    return paths


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument('out_dir', nargs='?', default='test_inputs', help='output folder (default: test_inputs)')
    for k, p in build_all(ap.parse_args().out_dir).items():
        print(f'{k:18s} {p}')
