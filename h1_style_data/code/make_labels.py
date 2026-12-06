"""Per-stride style labels and text for retargeted H1 clips.

Strides run between successive left-foot stance onsets of the human source (stored in the npz as human_stance_l/r),
and must contain exactly one right-foot stance onset. Features are measured on the H1 motion. Each stride gets the
clip's style label, a continuous stomp score (0 = typical neutral stride, 1 = typical march stride, from knee lift,
hip flexion and swing clearance), its heading change, and a text instruction.

Usage: python make_labels.py <root> <out_dir> <npz>:<style> [<npz>:<style> ...]
style is 'neutral' or 'stomp'. Frame indices refer to the npz (30 Hz).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

SCR, OUT = sys.argv[1], sys.argv[2]
items = [a.rsplit(':', 1) for a in sys.argv[3:]]
sys.path.insert(0, os.path.join(SCR, 'retarget'))
import retarget_h1 as rt

R = rt.H1Retargeter(os.path.join(SCR, 'h1m', 'unitree_h1', 'h1.xml'))
J = rt.H1_JOINTS[1:]

# 100STYLE 'March' = "high knees, swing arms at elbows"; the clearest cues on H1 are knee lift and bent-arm swing,
# foot impact is only moderately harder, so 'stomp' wording is secondary.
TEXT = {
    'neutral': ["walk normally", "walk forward at a relaxed, normal pace", "take ordinary, calm steps",
                "walk naturally with your arms hanging relaxed"],
    'stomp': ["march with high knees", "lift your knees high and swing your bent arms as you walk",
              "march forward, stomping your feet", "walk with high, stomping steps"],
}


def onsets(flags):
    return np.array([a for a, b in rt.segments(flags)], dtype=int)


def strides(z):
    Q, fps = z['qpos'].astype(float), float(z['frequency'])
    stl, str_ = z['human_stance_l'].astype(bool), z['human_stance_r'].astype(bool)
    sole = {s: np.array([R.sole(q, s) for q in Q]) for s in ('l', 'r')}
    lows = {s: np.array([R.corners(q, s)[:, 2].min() for q in Q]) for s in ('l', 'r')}
    L, Rr = onsets(stl), onsets(str_)
    w, x, y, zq = Q[:, 3], Q[:, 4], Q[:, 5], Q[:, 6]
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - zq * x), -1, 1)))
    yaw = np.unwrap(np.arctan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq)))
    ki = {s: 7 + J.index('knee_angle_' + s) for s in ('l', 'r')}
    hf = {s: 7 + J.index('hip_flexion_' + s) for s in ('l', 'r')}
    el = {'l': 7 + J.index('left_elbow'), 'r': 7 + J.index('right_elbow')}
    sy = {'l': 7 + J.index('l_arm_shy'), 'r': 7 + J.index('r_arm_shy')}
    vz = {s: np.gradient(sole[s][:, 2]) * fps for s in ('l', 'r')}
    rows = []
    for a, b in zip(L[:-1], L[1:]):
        dur = (b - a) / fps
        inner = Rr[(Rr > a) & (Rr < b)]
        if not 0.5 <= dur <= 2.2 or len(inner) != 1:
            continue
        seg = slice(a, b + 1)
        td = [('l', a), ('r', int(inner[0])), ('l', b)]
        rows.append(dict(
            start_frame=int(a), end_frame=int(b), duration_s=dur, cadence_spm=120 / dur,
            stride_len_m=float(np.linalg.norm(sole['l'][b, :2] - sole['l'][a, :2])),
            root_path_m=float(np.sum(np.linalg.norm(np.diff(Q[seg, :2], axis=0), axis=1))),
            speed_m_s=float(np.sum(np.linalg.norm(np.diff(Q[seg, :2], axis=0), axis=1)) / dur),
            turn_deg=float(np.degrees(abs(yaw[b] - yaw[a]))),
            knee_max_deg=float(np.degrees(max(Q[seg, ki['l']].max(), Q[seg, ki['r']].max()))),
            hip_flex_max_deg=float(-np.degrees(min(Q[seg, hf['l']].min(), Q[seg, hf['r']].min()))),
            clearance_cm=float(100 * max(lows['l'][seg].max(), lows['r'][seg].max())),
            touchdown_speed_m_s=float(np.median([-vz[s][max(0, t - 3):t + 1].min() for s, t in td])),
            elbow_bend_deg=float(np.degrees(np.mean([1.518 - np.median(Q[seg, el[s]]) for s in ('l', 'r')]))),
            shoulder_swing_deg=float(np.degrees(np.mean([np.ptp(Q[seg, sy[s]]) for s in ('l', 'r')]))),
            pelvis_pitch_deg=float(np.median(pitch[seg])),
        ))
    return pd.DataFrame(rows)


all_rows = []
for path, style in items:
    z = np.load(path, allow_pickle=False)
    D = strides(z)
    D.insert(0, 'style', style)
    D.insert(0, 'clip', os.path.basename(path).replace('.npz', ''))
    all_rows.append(D)
D = pd.concat(all_rows, ignore_index=True)
D['straight'] = D['turn_deg'] < 30

feats = ['knee_max_deg', 'hip_flex_max_deg', 'clearance_cm']
med = D.groupby('style')[feats].median()
if {'neutral', 'stomp'} <= set(med.index):
    span = med.loc['stomp'] - med.loc['neutral']
    D['stomp_score'] = ((D[feats] - med.loc['neutral']) / span).mean(axis=1)
rng = np.random.default_rng(0)
D['text'] = [TEXT[s][rng.integers(len(TEXT[s]))] for s in D['style']]
os.makedirs(OUT, exist_ok=True)
D.to_csv(os.path.join(OUT, 'stride_labels.csv'), index=False)
with open(os.path.join(OUT, 'text_templates.json'), 'w', encoding='utf-8') as f:
    json.dump(TEXT, f, indent=2)
pd.set_option('display.width', 250)
cols = ['cadence_spm', 'stride_len_m', 'speed_m_s', 'knee_max_deg', 'hip_flex_max_deg', 'clearance_cm',
        'touchdown_speed_m_s', 'elbow_bend_deg', 'shoulder_swing_deg', 'pelvis_pitch_deg', 'stomp_score']
print(D.groupby('style').agg(strides=('style', 'size'), straight=('straight', 'sum')).to_string())
summ = D.groupby('style')[cols].median().round(2)
print(summ.to_string())
summ.to_csv(os.path.join(OUT, 'style_summary.csv'))
# how well a single stride's stomp score separates the styles
if 'stomp_score' in D:
    ns, ss = D[D['style'] == 'neutral']['stomp_score'], D[D['style'] == 'stomp']['stomp_score']
    print(f"stomp_score: neutral strides above 0.5: {100 * np.mean(ns > 0.5):.0f}%, stomp strides below 0.5: {100 * np.mean(ss < 0.5):.0f}%")
