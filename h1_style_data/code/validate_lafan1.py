"""Retarget LAFAN1 BVH segments with our retargeter and compare against LocoMuJoCo's own H1 version
(Unitree's retargeting) of the same take.

Usage: python validate_lafan1.py <root> <take> <start_s> <dur_s> [--nolock]
"""
import os
import sys
import time

import mujoco
import numpy as np

SCR = sys.argv[1]
take, start_s, dur_s = sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
use_locks = '--nolock' not in sys.argv
sys.path.insert(0, os.path.join(SCR, 'retarget'))
import retarget_h1 as rt

FPS = 30.0
XML = os.path.join(SCR, 'h1m', 'unitree_h1', 'h1.xml')
K, meta = rt.load_human(os.path.join(SCR, 'data', 'lafan1_walk_bvh', take + '.bvh'), 'lafan1', fps=FPS,
                        frame_range=(int(start_s * 30), int((start_s + dur_s) * 30)),
                        analysis_dir=os.path.join(SCR, 'analysis'))
R = rt.H1Retargeter(XML)
t0 = time.time()
Q, V, info = R.retarget(K, FPS, use_contacts=use_locks)
el = time.time() - t0
print(f"{take} {start_s:.0f}-{start_s + dur_s:.0f}s: {len(Q)} frames in {el:.1f}s ({1000 * el / len(Q):.1f} ms/frame), scale {meta['scale']:.3f}, locks={use_locks}")

# reference
z = np.load(os.path.join(SCR, 'data', 'lafan1_h1', take + '.npz'), allow_pickle=False)
qr, fr = z['qpos'].astype(float), float(z['frequency'])
assert [str(x) for x in z['joint_names']] == rt.H1_JOINTS


def ref_at(times):
    idx = times * fr
    i0 = np.clip(np.floor(idx).astype(int), 0, len(qr) - 2)
    a = (idx - i0)[:, None]
    out = (1 - a) * qr[i0] + a * qr[i0 + 1]
    return out


times = start_s + np.arange(len(Q)) / FPS
# best lag by knee-angle cross-correlation (search +-0.2 s)
best = None
for lag in np.arange(-0.2, 0.2001, 1 / 120):
    qq = ref_at(times + lag)
    c = np.corrcoef(qq[:, 10], Q[:, 10])[0, 1]
    if best is None or c > best[1]:
        best = (lag, c)
lag = best[0]
Qr = ref_at(times + lag)
print(f"best lag {lag * 1000:.0f} ms")


def euler_pitch_roll(q):
    w, x, y, zz = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - zz * x), -1, 1)))
    roll = np.degrees(np.arctan2(2 * (w * x + y * zz), 1 - 2 * (x * x + y * y)))
    return pitch, roll


print(f"{'joint':16s} {'r':>6s} {'rms':>6s} {'bias':>6s}  ours[5,95]  ref[5,95]   (deg)")
for j in ['hip_flexion_l', 'knee_angle_l', 'ankle_angle_l', 'hip_adduction_l', 'hip_rotation_l', 'hip_flexion_r',
          'knee_angle_r', 'ankle_angle_r', 'back_bkz', 'l_arm_shy', 'l_arm_shx', 'left_elbow', 'r_arm_shy', 'right_elbow']:
    i = 7 + rt.H1_JOINTS[1:].index(j)
    a, b = np.degrees(Q[:, i]), np.degrees(Qr[:, i])
    r = np.corrcoef(a, b)[0, 1]
    print(f"{j:16s} {r:6.2f} {np.sqrt(np.mean((a - b) ** 2)):6.1f} {np.mean(a - b):6.1f}  "
          f"{np.percentile(a, 5):5.0f},{np.percentile(a, 95):4.0f}  {np.percentile(b, 5):5.0f},{np.percentile(b, 95):4.0f}")
pa, ra = euler_pitch_roll(Q)
pb, rb = euler_pitch_roll(Qr)
print(f"pelvis pitch     r {np.corrcoef(pa, pb)[0, 1]:.2f}  ours median {np.median(pa):+.1f}  ref {np.median(pb):+.1f}")
print(f"pelvis roll      r {np.corrcoef(ra, rb)[0, 1]:.2f}")
sp_o = np.linalg.norm(np.diff(Q[:, :2], axis=0), axis=1) * FPS
sp_r = np.linalg.norm(np.diff(Qr[:, :2], axis=0), axis=1) * FPS
print(f"root speed median ours {np.median(sp_o):.2f} ref {np.median(sp_r):.2f} ratio {np.median(sp_o) / np.median(sp_r):.3f} (scale {meta['scale']:.3f})")


def foot_quality(Qx, label):
    out = []
    soles = {s: np.array([R.sole(q, s) for q in Qx]) for s in ('l', 'r')}
    lows = np.array([min(R.sole(q, s, loc)[2] for s in ('l', 'r') for loc in (rt.SOLE_HEEL, rt.SOLE_TOE)) for q in Qx])
    slide = []
    for s in ('l', 'r'):
        p = soles[s]
        v = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) * FPS
        contact = p[:-1, 2] < 0.02 + np.percentile(lows, 5)
        slide.append(v[contact])
    slide = np.concatenate(slide)
    float_frac = np.mean(lows > 0.03)
    lim = 0
    lo, hi = R.lo, R.hi
    at = (Qx[:, 7:] <= lo + 0.01) | (Qx[:, 7:] >= hi - 0.01)
    print(f"  {label}: stance-foot slide median {np.median(slide):.3f} m/s, p90 {np.percentile(slide, 90):.3f}; lowest point min {lows.min():+.3f} m; "
          f"frames with both feet >3 cm up {100 * float_frac:.1f}%; any joint at limit {100 * at.any(axis=1).mean():.1f}% of frames")


foot_quality(Q, 'ours')
foot_quality(Qr, 'ref ')
np.savez(os.path.join(SCR, 'retarget', f'val_{take}_{int(start_s)}.npz'), Q=Q, Qr=Qr, times=times)
