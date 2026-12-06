"""Retarget 100STYLE forward-walk clips to H1 and check (a) physical quality and (b) whether the style survives.

Usage: python run_style100_h1.py <root> <out_dir> Style1 [Style2 ...]
"""
import os
import sys
import time

import mujoco
import numpy as np
import pandas as pd

SCR, OUT = sys.argv[1], sys.argv[2]
styles = sys.argv[3:]
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(SCR, 'retarget'))
import retarget_h1 as rt

FPS = 30.0
R = rt.H1Retargeter(os.path.join(SCR, 'h1m', 'unitree_h1', 'h1.xml'))
cuts = pd.read_csv(os.path.join(SCR, 'data', 'style100_fw', 'Frame_Cuts.csv'))
lo, hi = R.lo, R.hi
J = rt.H1_JOINTS[1:]


def h1_metrics(Q):
    soles = {s: np.array([R.sole(q, s) for q in Q]) for s in ('l', 'r')}
    toes = {s: np.array([R.sole(q, s, rt.SOLE_TOE) for q in Q]) for s in ('l', 'r')}
    heels = {s: np.array([R.sole(q, s, rt.SOLE_HEEL) for q in Q]) for s in ('l', 'r')}
    out = {}
    clear, td, slide = [], [], []
    for s in ('l', 'r'):
        low = np.minimum(toes[s][:, 2], heels[s][:, 2])
        vh = np.linalg.norm(np.gradient(soles[s][:, :2], axis=0) * FPS, axis=1)
        contact = low < 0.02
        slide.append(vh[contact])
        clear.append(np.percentile(soles[s][:, 2], 98))
        vz = np.gradient(soles[s][:, 2]) * FPS
        for t in np.where(contact[1:] & ~contact[:-1])[0]:
            td.append(-vz[max(0, t - 3):t + 1].min())
    ki = [7 + J.index('knee_angle_l'), 7 + J.index('knee_angle_r')]
    hf = [7 + J.index('hip_flexion_l'), 7 + J.index('hip_flexion_r')]
    w, x, y, z = Q[:, 3], Q[:, 4], Q[:, 5], Q[:, 6]
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    sp = np.linalg.norm(np.diff(Q[:, :2], axis=0), axis=1) * FPS
    sig = Q[:, hf[0]] - Q[:, hf[0]].mean()
    spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig))))
    fr = np.fft.rfftfreq(len(sig), 1 / FPS)
    band = (fr > 0.3) & (fr < 3)
    out['speed_m_s'] = np.median(sp)
    out['cadence_spm'] = 120 * fr[band][np.argmax(spec[band])]
    out['knee_max_deg'] = np.degrees(np.mean([np.percentile(Q[:, i], 98) for i in ki]))
    out['hip_flex_max_deg'] = -np.degrees(np.mean([np.percentile(Q[:, i], 2) for i in hf]))
    out['swing_clearance_cm'] = 100 * np.mean(clear)
    out['touchdown_speed_m_s'] = np.median(td) if td else np.nan
    out['pelvis_pitch_deg'] = np.median(pitch)
    out['slide_median_m_s'] = np.median(np.concatenate(slide))
    out['slide_p90_m_s'] = np.percentile(np.concatenate(slide), 90)
    lows = np.array([R.lowest_point(q) for q in Q])
    out['lowest_min_cm'] = 100 * lows.min()
    out['both_feet_up_pct'] = 100 * np.mean(lows > 0.03)
    at = (Q[:, 7:] <= lo + 0.01) | (Q[:, 7:] >= hi - 0.01)
    out['any_limit_pct'] = 100 * at.any(axis=1).mean()
    out['limits_by_joint'] = '; '.join(f"{J[i]} {100 * at[:, i].mean():.1f}%" for i in range(len(J)) if at[:, i].mean() > 0.005)
    return out


rows = {}
for st in styles:
    r = cuts[cuts.STYLE_NAME == st].iloc[0]
    K, meta = rt.load_human(os.path.join(SCR, 'data', 'style100_fw', f'{st}_FW.bvh'), 'style100', fps=FPS,
                            frame_range=(int(r.FW_START), int(r.FW_STOP)), analysis_dir=os.path.join(SCR, 'analysis'))
    t0 = time.time()
    Q, V, info = R.retarget(K, FPS)
    print(f"{st}: {len(Q)} frames ({len(Q) / FPS:.0f} s) in {time.time() - t0:.0f} s, scale {meta['scale']:.3f}, ankle offset "
          f"{np.degrees(info['ankle_offset']['l']):+.1f}/{np.degrees(info['ankle_offset']['r']):+.1f} deg", flush=True)
    rt.save_npz(os.path.join(OUT, f'100style_{st}_FW_h1.npz'), Q, V, FPS, meta,
                extra=dict(human_stance_l=info['stance_l'], human_stance_r=info['stance_r']))
    rows[st] = h1_metrics(Q)

D = pd.DataFrame(rows).T
pd.set_option('display.width', 250)
print(D.drop(columns=['limits_by_joint']).round(3).to_string())
for st in D.index:
    print(f"{st} joints at limit: {D.loc[st, 'limits_by_joint']}")
D.to_csv(os.path.join(OUT, 'h1_metrics.csv'))
