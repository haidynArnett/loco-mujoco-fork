"""Physical-quality checks for retargeted H1 clips (npz with qpos, frequency, human_stance_l/r).

Usage: python eval_quality.py <root> <npz> [<npz> ...]
"""
import os
import sys

import mujoco
import numpy as np

SCR = sys.argv[1]
sys.path.insert(0, os.path.join(SCR, 'retarget'))
import retarget_h1 as rt

XML = os.path.join(SCR, 'h1m', 'unitree_h1', 'h1.xml')
R = rt.H1Retargeter(XML)
m, d = R.m, R.d
floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'floor')


def quality(path):
    z = np.load(path, allow_pickle=False)
    Q, fps = z['qpos'].astype(float), float(z['frequency'])
    st = {'l': z['human_stance_l'].astype(bool), 'r': z['human_stance_r'].astype(bool)}
    n = len(Q)
    sole = {s: np.array([R.sole(q, s) for q in Q]) for s in ('l', 'r')}
    corners = {s: np.array([R.corners(q, s) for q in Q]) for s in ('l', 'r')}
    low = {s: corners[s][:, :, 2].min(axis=1) for s in ('l', 'r')}
    out = {}
    # 1. sole steps at stance transitions vs. other frames
    trans, other = [], []
    for s in ('l', 'r'):
        step = np.linalg.norm(np.diff(sole[s], axis=0), axis=1)
        tr = np.zeros(n - 1, bool)
        for (a, b) in rt.segments(st[s]):
            for t in (a - 1, a, b, b + 1):
                if 0 <= t < n - 1:
                    tr[t] = True
        trans.append(step[tr]); other.append(step[~tr])
    trans, other = np.concatenate(trans), np.concatenate(other)
    out['sole step at stance switch, median / max (cm)'] = f"{100 * np.median(trans):.1f} / {100 * trans.max():.1f}"
    out['sole step elsewhere, median / p99 (cm)'] = f"{100 * np.median(other):.1f} / {100 * np.percentile(other, 99):.1f}"
    # 2. root acceleration
    p = Q[:, :3]
    acc = np.linalg.norm(np.diff(p[:, :2], 2, axis=0), axis=1) * fps ** 2
    accz = np.abs(np.diff(p[:, 2], 2)) * fps ** 2
    out['root horiz. accel p99 / max (m/s^2)'] = f"{np.percentile(acc, 99):.1f} / {acc.max():.1f}"
    out['root vert. accel p99 / max (m/s^2)'] = f"{np.percentile(accz, 99):.1f} / {accz.max():.1f}"
    # 3. swing clearance (lowest corner at the middle third of each swing)
    mids = []
    for s in ('l', 'r'):
        segs = rt.segments(st[s])
        for (a0, b0), (a1, b1) in zip(segs[:-1], segs[1:]):
            L = a1 - b0 - 1
            if L >= 6:
                mids.append(low[s][b0 + 1 + L // 3: a1 - L // 3].min())
    mids = np.array(mids)
    out['mid-swing clearance median (cm); swings < 1 cm'] = f"{100 * np.median(mids):.1f}; {100 * np.mean(mids < 0.01):.0f}% of {len(mids)}"
    # 4. stance foot contact
    fl, pen = [], []
    for s in ('l', 'r'):
        fl.append(low[s][st[s]])
    fl = np.concatenate(fl)
    allmin = np.minimum(low['l'], low['r'])
    out['stance foot >1 cm above floor (% of stance frames)'] = f"{100 * np.mean(fl > 0.01):.1f}"
    out['deepest penetration (mm); frames < -3 mm'] = f"{1000 * allmin.min():.1f}; {100 * np.mean(allmin < -0.003):.1f}%"
    out['both feet >3 cm up (% frames)'] = f"{100 * np.mean(allmin > 0.03):.1f}"
    # 5. stance slide on human stance frames
    sl = []
    for s in ('l', 'r'):
        v = np.linalg.norm(np.gradient(sole[s][:, :2], axis=0) * fps, axis=1)
        sl.append(v[st[s]])
    sl = np.concatenate(sl)
    out['stance slide median / p90 (cm/s)'] = f"{100 * np.median(sl):.1f} / {100 * np.percentile(sl, 90):.1f}"
    # 6. self contacts (anything but the floor)
    selfc = 0
    for q in Q[::2]:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        if any(c.geom1 != floor and c.geom2 != floor and c.dist < -0.002 for c in d.contact[:d.ncon]):
            selfc += 1
    out['frames with self-contact deeper than 2 mm (%)'] = f"{100 * selfc / len(Q[::2]):.1f}"
    # 7. MJCF joint limits
    at = (Q[:, 7:] <= R.mjcf_lo + 0.01) | (Q[:, 7:] >= R.mjcf_hi - 0.01)
    beyond = (Q[:, 7:] < R.mjcf_lo - 1e-6) | (Q[:, 7:] > R.mjcf_hi + 1e-6)
    out['frames with any joint within 0.01 rad of MJCF limit (%)'] = f"{100 * at.any(axis=1).mean():.1f}"
    out['frames beyond MJCF limits (%)'] = f"{100 * beyond.any(axis=1).mean():.1f}"
    return out


for f in sys.argv[2:]:
    print('=====', os.path.basename(f))
    for k, v in quality(f).items():
        print(f'  {k:52s} {v}')
