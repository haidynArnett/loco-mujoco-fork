"""Gait and style features of the Unitree H1 from joint positions (qpos) alone.

No contact flags are needed, so the same code runs on expert clips and on policy rollouts.
Needs numpy and pandas only (mujoco is used only by verify_fk to check the built-in kinematics).

Pipeline (per episode, any frame rate)
1. Forward kinematics of both legs (pelvis -> hip yaw/roll/pitch -> knee -> ankle; constants of the LocoMuJoCo H1
   MJCF are built in): per foot the height of the lowest of the 4 sole corners and the sole-centre position.
2. Ground level = median over frames of min(left, right lowest-corner height). Heights are taken relative to it.
3. Stance per foot by hysteresis on 50 ms-smoothed signals: enter when height < 4 cm AND horizontal sole speed
   < 0.5 m/s, leave when height > 5.5 cm OR speed > 0.8 m/s; fill swing gaps < 0.1 s, drop stance runs < 0.1 s and
   runs that never get below 1.5 cm. Speeds are central differences over +-1/30 s.
4. Touch-down = first frame of a stance run (a run already active at frame 0 is not a touch-down).
   Stride = successive left touch-downs a < b, 0.5 s <= (b - a)/fps <= 2.2 s, exactly one right touch-down inside.
5. Per-stride features (joint angles and foot kinematics smoothed with a 20 ms Gaussian) and
   stomp_score = mean over (knee_max, hip_flex_max, clearance) of (x - neutral) / (march - neutral) with FIXED
   medians from h1_style_data/labels/style_summary.csv: 0 = typical Neutral stride, 1 = typical March stride.

The thresholds are the ones validated in the prototype (stride F1 against the human-flag labels under 1-3 deg joint
noise, +-2 cm height offsets and foot sliding). This file gives the same strides and features as the prototype
(checked by run_tests.py); only the kinematics and the hysteresis are vectorised.

Python use
    import gait_metrics as gm
    G = gm.GaitAnalyzer()
    res = G.analyze(qpos, fps=100.0)     # qpos (T, 26): root xyz, root quat wxyz, 19 joints (LocoMuJoCo H1 order)
    res.strides                          # DataFrame, one row per stride
    res.summary                          # dict
    res.stance                           # (T, 2) bool, left / right
CLI
    python gait_metrics.py FILE.npz [--fps F] [--out-strides S.csv] [--out-summary E.csv]
    FILE.npz has 'qpos' (T, 26) and optionally 'frequency' and 'split_points' (each split is one episode).
"""
import argparse
import csv
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_ROOT = os.path.abspath(os.path.join(HERE, '..'))
REFERENCE_DIR = os.path.join(EVAL_ROOT, 'reference')
DATA = os.environ.get('H1_STYLE_DATA', os.path.abspath(os.path.join(EVAL_ROOT, '..', 'h1_style_data')))

# stance detection and stride rules (lengths in m, speeds in m/s, times in s) -- validated values, do not tune
DEFAULT_PARAMS = dict(
    h_on=0.04, h_off=0.055, v_on=0.5, v_off=0.8,
    h_contact=0.015,           # a stance run must reach this height at least once (foot really on the floor)
    min_stance_s=0.10, min_swing_s=0.10,
    signal_smooth_s=0.05,      # Gaussian sigma applied to the detection signals (height, sole xy)
    feature_smooth_s=0.02,     # Gaussian sigma on joint angles and foot kinematics before the features
    deriv_dt_s=1.0 / 30.0,     # half-step of the central differences
    td_window_s=0.10,          # touch-down speed = max downward sole speed in [td - window, td]
    stride_min_s=0.5, stride_max_s=2.2,
    ground='auto',             # 'auto' (median of per-frame min over both feet) or a number in metres
    drop_initial_onset=True,   # a stance run that is already active at frame 0 is not a touch-down
)

H1_JOINTS = ['root', 'hip_rotation_l', 'hip_adduction_l', 'hip_flexion_l', 'knee_angle_l', 'ankle_angle_l',
             'hip_rotation_r', 'hip_adduction_r', 'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r', 'back_bkz',
             'l_arm_shy', 'l_arm_shx', 'l_arm_shz', 'left_elbow', 'r_arm_shy', 'r_arm_shx', 'r_arm_shz', 'right_elbow']
QI = {n: 7 + i for i, n in enumerate(H1_JOINTS[1:])}          # qpos index of each hinge joint
NQ = 26

STOMP_FEATURES = ('knee_max_deg', 'hip_flex_max_deg', 'clearance_cm')
STRIDE_FEATURES = ['cadence_spm', 'stride_len_m', 'speed_m_s', 'turn_deg', 'knee_max_deg', 'hip_flex_max_deg',
                   'clearance_cm', 'touchdown_speed_m_s', 'elbow_bend_deg', 'shoulder_swing_deg', 'pelvis_pitch_deg']
STRIDE_COLUMNS = ['start_frame', 'end_frame', 'right_td_frame', 't_start_s', 'duration_s', 'cadence_spm',
                  'stride_len_m', 'root_path_m', 'speed_m_s', 'turn_deg', 'turn_signed_deg', 'turn_rate_deg_s',
                  'turn_rate_signed_deg_s', 'knee_max_deg', 'hip_flex_max_deg', 'clearance_cm',
                  'touchdown_speed_m_s', 'elbow_bend_deg', 'shoulder_swing_deg', 'pelvis_pitch_deg']
# copy of h1_style_data/labels/style_summary.csv (fixed stomp_score anchors)
EMBEDDED_MEDIANS = {
    'neutral': dict(knee_max_deg=62.92, hip_flex_max_deg=28.07, clearance_cm=4.53),
    'stomp': dict(knee_max_deg=90.98, hip_flex_max_deg=52.26, clearance_cm=13.57),
}

# ----------------------------------------------------------------------------- H1 leg kinematics
# LocoMuJoCo H1 MJCF (unitree_h1/h1.xml): body offsets in the parent frame and hinge axes. All body quaternions in
# these chains are identity and all joint anchors are at the body origin, so x_child = x_parent + R_parent @ pos and
# R_child = R_parent @ Rot(axis, q).
LEG_CHAIN = {
    'l': [((0.0, 0.0875, -0.1742), 'z', 'hip_rotation_l'), ((0.039468, 0.0, 0.0), 'x', 'hip_adduction_l'),
          ((0.0, 0.11536, 0.0), 'y', 'hip_flexion_l'), ((0.0, 0.0, -0.4), 'y', 'knee_angle_l'),
          ((0.0, 0.0, -0.4), 'y', 'ankle_angle_l')],
    'r': [((0.0, -0.0875, -0.1742), 'z', 'hip_rotation_r'), ((0.039468, 0.0, 0.0), 'x', 'hip_adduction_r'),
          ((0.0, -0.11536, 0.0), 'y', 'hip_flexion_r'), ((0.0, 0.0, -0.4), 'y', 'knee_angle_r'),
          ((0.0, 0.0, -0.4), 'y', 'ankle_angle_r')],
}
SOLE = np.array([0.055, 0.0, -0.07])            # sole centre in the ankle-link frame
SOLE_CORNERS = np.array([[-0.065, 0.04, -0.07], [-0.065, -0.04, -0.07], [0.175, 0.04, -0.07], [0.175, -0.04, -0.07]])


def quat_to_mat(q):
    """(N, 4) wxyz -> (N, 3, 3); the quaternion is normalised first (as MuJoCo does for a free joint)."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z); R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y); R[:, 2, 1] = 2 * (y * z + w * x); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _rot_axis(axis, a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((len(a), 3, 3))
    i, j, k = {'x': (0, 1, 2), 'y': (1, 2, 0), 'z': (2, 0, 1)}[axis]
    R[:, i, i] = 1.0
    R[:, j, j] = c; R[:, j, k] = -s
    R[:, k, j] = s; R[:, k, k] = c
    return R


def ankle_frames(Q):
    """World position (T, 2, 3) and rotation (T, 2, 3, 3) of the left / right ankle links."""
    Q = np.asarray(Q, float)
    p0, R0 = Q[:, :3], quat_to_mat(Q[:, 3:7])
    P, Rs = np.empty((len(Q), 2, 3)), np.empty((len(Q), 2, 3, 3))
    for k, side in enumerate(('l', 'r')):
        p, R = p0, R0
        for pos, axis, joint in LEG_CHAIN[side]:
            p = p + R @ np.asarray(pos)
            R = R @ _rot_axis(axis, Q[:, QI[joint]])
        P[:, k], Rs[:, k] = p, R
    return P, Rs


def verify_fk(xml_path, n=200, seed=0):
    """Max |difference| of ankle positions / rotations between ankle_frames and mujoco.mj_kinematics on random
    poses of the given H1 MJCF (should be ~1e-15)."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    Q = np.zeros((n, m.nq))
    Q[:, :3] = rng.normal(0, 1, (n, 3))
    Q[:, 3:7] = rng.normal(0, 1, (n, 4))
    Q[:, 7:] = rng.uniform(-1.5, 1.5, (n, m.nq - 7))
    P, R = ankle_frames(Q)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in ('left_ankle_link', 'right_ankle_link')]
    ep = er = 0.0
    for t in range(n):
        d.qpos[:] = Q[t]
        mujoco.mj_kinematics(m, d)
        for k, b in enumerate(ids):
            ep = max(ep, float(np.abs(d.xpos[b] - P[t, k]).max()))
            er = max(er, float(np.abs(d.xmat[b].reshape(3, 3) - R[t, k]).max()))
    return ep, er


# ----------------------------------------------------------------------------- reference medians and stomp score
def _first_existing(paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


def load_reference_medians(path=None):
    """Fixed per-style medians of the stomp features (never re-estimated from evaluated data).
    Order: given path (json or csv), reference/expert_reference.json, DATA/labels/style_summary.csv, embedded copy."""
    p = _first_existing([path, os.path.join(REFERENCE_DIR, 'expert_reference.json'),
                         os.path.join(DATA, 'labels', 'style_summary.csv')])
    if p is None:
        return {k: dict(v) for k, v in EMBEDDED_MEDIANS.items()}, 'embedded copy of style_summary.csv'
    if p.endswith('.json'):
        with open(p, encoding='utf-8') as f:
            return {s: {k: float(v[k]) for k in STOMP_FEATURES}
                    for s, v in json.load(f)['stomp_reference_medians'].items()}, p
    with open(p, newline='', encoding='utf-8') as f:
        rows = {r['style']: r for r in csv.DictReader(f)}
    return {s: {k: float(rows[s][k]) for k in STOMP_FEATURES} for s in ('neutral', 'stomp')}, p


def stomp_score(df, ref=None):
    """mean over knee_max, hip_flex_max, clearance of (x - neutral) / (march - neutral); 0 = Neutral, 1 = March."""
    ref = ref or load_reference_medians()[0]
    n, m = ref['neutral'], ref['stomp']
    return np.mean([(np.asarray(df[k], float) - n[k]) / (m[k] - n[k]) for k in STOMP_FEATURES], axis=0)


# ----------------------------------------------------------------------------- signal helpers
def gauss_smooth(x, sigma_frames):
    """Zero-phase Gaussian smoothing along axis 0 with reflect padding; sigma in frames (< 0.3 = no-op)."""
    x = np.asarray(x, float)
    if sigma_frames < 0.3 or len(x) < 3:
        return x.copy()
    r = int(np.ceil(3 * sigma_frames))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_frames) ** 2)
    k /= k.sum()
    flat = x.reshape(len(x), -1)
    r_eff = min(r, len(x) - 1)
    k_eff = k[r - r_eff:r + r_eff + 1] / k[r - r_eff:r + r_eff + 1].sum()
    xp = np.pad(flat, [(r_eff, r_eff), (0, 0)], mode='reflect')
    out = np.stack([np.convolve(xp[:, i], k_eff, mode='valid') for i in range(flat.shape[1])], axis=1)
    return out.reshape(x.shape)


def central_diff(x, fps, h):
    """(x[t+h] - x[t-h]) / time, indices clamped at the ends (= np.gradient for h = 1)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return np.zeros_like(x)
    i = np.arange(n)
    a, b = np.clip(i - h, 0, n - 1), np.clip(i + h, 0, n - 1)
    dt = ((b - a) / fps).reshape((-1,) + (1,) * (x.ndim - 1))
    return (x[b] - x[a]) / dt


def runs(flags):
    """Inclusive (start, end) index pairs of True runs."""
    f = np.concatenate([[False], np.asarray(flags, bool), [False]])
    d = np.diff(f.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def hysteresis_stance(h, v, h_on, h_off, v_on, v_off):
    """Enter stance when h < h_on and v < v_on, leave when h > h_off or v > v_off. With h_on <= h_off and
    v_on <= v_off the two events exclude each other, so the state is the last event (vectorised; identical to the
    frame loop of the prototype, NaN = no event)."""
    h, v = np.asarray(h, float), np.asarray(v, float)
    enter = (h < h_on) & (v < v_on)
    leave = (h > h_off) | (v > v_off)
    idx = np.where(enter | leave, np.arange(len(h)), -1)
    idx = np.maximum.accumulate(idx) if len(idx) else idx
    return np.where(idx >= 0, enter[np.maximum(idx, 0)], False)


def clean_stance(st, h, fps, min_stance_s, min_swing_s, h_contact=None):
    """Fill short swing gaps, drop stance runs that never get below h_contact, drop short stance runs."""
    st = st.copy()
    n_sw, n_st = max(1, int(round(min_swing_s * fps))), max(1, int(round(min_stance_s * fps)))
    for a, b in runs(~st):                       # short swing gaps between two stance runs -> stance
        if a > 0 and b < len(st) - 1 and b - a + 1 < n_sw:
            st[a:b + 1] = True
    for a, b in runs(st):
        if b - a + 1 < n_st or (h_contact is not None and h[a:b + 1].min() > h_contact):
            st[a:b + 1] = False
    return st


def quat_pitch_yaw(Q):
    w, x, y, z = Q[:, 3], Q[:, 4], Q[:, 5], Q[:, 6]
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return pitch, yaw


def pelvis_tilt_deg(Q):
    """Angle between the pelvis z axis and the world vertical (deg); NaN where the quaternion is not finite."""
    q = np.asarray(Q, float)[:, 3:7]
    n2 = np.sum(q * q, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        cz = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2) / n2
    return np.degrees(np.arccos(np.clip(cz, -1, 1)))


# ----------------------------------------------------------------------------- analyzer
@dataclass
class Result:
    strides: pd.DataFrame
    summary: dict
    stance: np.ndarray
    signals: dict = field(repr=False, default=None)


class GaitAnalyzer:
    def __init__(self, params=None, ref_medians=None, ref_path=None):
        self.p = dict(DEFAULT_PARAMS, **(params or {}))
        if not (self.p['h_on'] <= self.p['h_off'] and self.p['v_on'] <= self.p['v_off']):
            raise ValueError('need h_on <= h_off and v_on <= v_off')
        if ref_medians is None:
            ref_medians, self.ref_source = load_reference_medians(ref_path)
        else:
            self.ref_source = 'given'
        self.ref = ref_medians
        self.qi = QI

    # -- kinematics
    def feet(self, Q):
        """Lowest sole-corner height (T, 2) and sole-centre position (T, 2, 3) for (left, right)."""
        P, R = ankle_frames(Q)
        low = P[:, :, 2] + (R[:, :, 2, :] @ SOLE_CORNERS.T).min(axis=2)
        sole = P + R @ SOLE
        return low, sole

    def signals(self, Q, fps, feet=None):
        p = self.p
        low, sole = feet if feet is not None else self.feet(Q)
        ground = float(np.nanmedian(low.min(axis=1))) if p['ground'] == 'auto' else float(p['ground'])
        sig_f = p['signal_smooth_s'] * fps
        h = gauss_smooth(low - ground, sig_f)
        xy = gauss_smooth(sole[:, :, :2].reshape(len(Q), -1), sig_f).reshape(len(Q), 2, 2)
        hstep = max(1, int(round(p['deriv_dt_s'] * fps)))
        v = np.linalg.norm(central_diff(xy, fps, hstep), axis=2)
        return dict(low=low, sole=sole, ground=ground, h=h, v=v, hstep=hstep)

    def detect_stance(self, sig, fps):
        p = self.p
        st = np.zeros(sig['h'].shape, bool)
        for k in range(2):
            s = hysteresis_stance(sig['h'][:, k], sig['v'][:, k], p['h_on'], p['h_off'], p['v_on'], p['v_off'])
            st[:, k] = clean_stance(s, sig['h'][:, k], fps, p['min_stance_s'], p['min_swing_s'], p['h_contact'])
        return st

    def touchdowns(self, flags):
        on = np.array([a for a, b in runs(flags)], dtype=int)
        if self.p['drop_initial_onset']:
            on = on[on > 0]
        return on

    # -- strides
    def strides(self, Q, fps, stance, sig):
        p, qi = self.p, self.qi
        Q = np.asarray(Q, float)
        Qa = Q.copy()
        sole, ground = sig['sole'], sig['ground']
        low_rel = sig['low'] - ground
        if p['feature_smooth_s'] > 0:            # same smoothing for joint angles and the foot kinematics
            sf = p['feature_smooth_s'] * fps
            Qa[:, 7:] = gauss_smooth(Q[:, 7:], sf)
            low_rel = gauss_smooth(low_rel, sf)
            sole = gauss_smooth(sole.reshape(len(Q), -1), sf).reshape(sole.shape)
        L, Rr = self.touchdowns(stance[:, 0]), self.touchdowns(stance[:, 1])
        pitch, yaw = quat_pitch_yaw(Q)
        vz = central_diff(sole[:, :, 2], fps, sig['hstep'])
        w = max(1, int(round(p['td_window_s'] * fps)))
        ki = [qi['knee_angle_l'], qi['knee_angle_r']]
        hf = [qi['hip_flexion_l'], qi['hip_flexion_r']]
        el = [qi['left_elbow'], qi['right_elbow']]
        sy = [qi['l_arm_shy'], qi['r_arm_shy']]
        rows = []
        for a, b in zip(L[:-1], L[1:]):
            dur = (b - a) / fps
            inner = Rr[(Rr > a) & (Rr < b)]
            if not p['stride_min_s'] <= dur <= p['stride_max_s'] or len(inner) != 1:
                continue
            seg = slice(a, b + 1)
            td = [(0, a), (1, int(inner[0])), (0, b)]
            path = float(np.sum(np.linalg.norm(np.diff(Q[seg, :2], axis=0), axis=1)))
            dyaw = float(np.degrees(yaw[b] - yaw[a]))
            rows.append(dict(
                start_frame=int(a), end_frame=int(b), right_td_frame=int(inner[0]),
                t_start_s=a / fps, duration_s=dur, cadence_spm=120 / dur,
                stride_len_m=float(np.linalg.norm(sole[b, 0, :2] - sole[a, 0, :2])),
                root_path_m=path, speed_m_s=path / dur,
                turn_deg=abs(dyaw), turn_signed_deg=dyaw, turn_rate_deg_s=abs(dyaw) / dur,
                turn_rate_signed_deg_s=dyaw / dur,              # + = turning left (counter-clockwise from above)
                knee_max_deg=float(np.degrees(Qa[seg][:, ki].max())),
                hip_flex_max_deg=float(-np.degrees(Qa[seg][:, hf].min())),
                clearance_cm=float(100 * low_rel[seg].max()),
                touchdown_speed_m_s=float(np.median([-vz[max(0, t - w):t + 1, s].min() for s, t in td])),
                elbow_bend_deg=float(np.degrees(np.mean([1.518 - np.median(Qa[seg, j]) for j in el]))),
                shoulder_swing_deg=float(np.degrees(np.mean([np.ptp(Qa[seg, j]) for j in sy]))),
                pelvis_pitch_deg=float(np.median(pitch[seg])),
            ))
        D = pd.DataFrame(rows, columns=STRIDE_COLUMNS)
        D['straight'] = (D['turn_deg'] < 30).astype(bool)
        D['stomp_score'] = stomp_score(D, self.ref) if len(D) else np.zeros(0)
        return D

    # -- episode summary
    def summary(self, Q, fps, D, stance, sig):
        Q = np.asarray(Q, float)
        n = len(Q)
        dur = (n - 1) / fps if n > 1 else 0.0
        xy = Q[:, :2]
        raw_path = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
        sm = gauss_smooth(xy, 0.25 * fps)                       # remove the per-step sway of the pelvis
        dist = float(np.sum(np.linalg.norm(np.diff(sm, axis=0), axis=1)))
        cover = float(np.sum(D['duration_s']) / dur) if len(D) and dur > 0 else 0.0
        jit = float(np.degrees(np.sqrt(np.mean((Q[:, 7:] - gauss_smooth(Q[:, 7:], 0.03 * fps)) ** 2)))) if n > 2 else np.nan
        out = dict(
            n_frames=n, fps=fps, duration_s=dur,
            distance_m=dist, root_path_m=raw_path,
            net_displacement_m=float(np.linalg.norm(xy[-1] - xy[0])) if n else 0.0,
            mean_speed_m_s=dist / dur if dur > 0 else np.nan,
            n_strides=int(len(D)), n_touchdowns_l=int(len(self.touchdowns(stance[:, 0]))),
            n_touchdowns_r=int(len(self.touchdowns(stance[:, 1]))), stride_time_coverage=cover,
            stance_frac_l=float(stance[:, 0].mean()) if n else np.nan,
            stance_frac_r=float(stance[:, 1].mean()) if n else np.nan,
            double_support_frac=float((stance[:, 0] & stance[:, 1]).mean()) if n else np.nan,
            no_support_frac=float((~stance[:, 0] & ~stance[:, 1]).mean()) if n else np.nan,
            ground_m=sig['ground'], root_height_median_m=float(np.median(Q[:, 2])) if n else np.nan,
            root_height_min_m=float(Q[:, 2].min()) if n else np.nan, joint_jitter_deg=jit,
        )
        for k in STRIDE_FEATURES + ['stomp_score']:
            out['median_' + k] = float(np.median(D[k])) if len(D) else np.nan
        out['frac_strides_stomp_gt_0.5'] = float(np.mean(D['stomp_score'] > 0.5)) if len(D) else np.nan
        return out

    def analyze(self, Q, fps, stance=None, feet=None):
        """Q: (T, 26) qpos (finite). stance: optional (T, 2) bool flags to use instead of the kinematic detection."""
        Q = np.asarray(Q, float)
        if len(Q) == 0:
            D = pd.DataFrame(columns=STRIDE_COLUMNS + ['straight', 'stomp_score'])
            return Result(D, dict(n_frames=0, n_strides=0), np.zeros((0, 2), bool), None)
        sig = self.signals(Q, fps, feet)
        st = self.detect_stance(sig, fps) if stance is None else np.asarray(stance, bool)
        D = self.strides(Q, fps, st, sig)
        return Result(D, self.summary(Q, fps, D, st, sig), st, sig)


# ----------------------------------------------------------------------------- files
def load_episodes(path, fps=None):
    """[(qpos, fps), ...] from an npz with 'qpos' (T, 26) and optional 'frequency' / 'split_points'."""
    z = np.load(path, allow_pickle=False)
    Q = np.asarray(z['qpos'], float)
    if fps is None:
        if 'frequency' not in z.files:
            raise ValueError(f'{path}: no frequency stored, pass --fps')
        fps = float(z['frequency'])
    sp = np.asarray(z['split_points']).astype(int) if 'split_points' in z.files else np.array([0, len(Q)])
    return [(Q[a:b], fps) for a, b in zip(sp[:-1], sp[1:])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('file')
    ap.add_argument('--fps', type=float, default=None)
    ap.add_argument('--out-strides', default=None)
    ap.add_argument('--out-summary', default=None)
    a = ap.parse_args()
    G = GaitAnalyzer()
    print(f'reference medians: {G.ref_source}')
    allD, allS = [], []
    for i, (Q, fps) in enumerate(load_episodes(a.file, a.fps)):
        r = G.analyze(Q, fps)
        r.strides.insert(0, 'episode', i)
        allD.append(r.strides)
        allS.append(dict(episode=i, **r.summary))
        s = r.summary
        print(f'episode {i}: {s["duration_s"]:.1f} s, {s["distance_m"]:.1f} m, {s["mean_speed_m_s"]:.2f} m/s, '
              f'{s["n_strides"]} strides, median stomp_score {s["median_stomp_score"]:.2f}, '
              f'cadence {s["median_cadence_spm"]:.0f} spm')
    if a.out_strides:
        pd.concat(allD, ignore_index=True).to_csv(a.out_strides, index=False)
    if a.out_summary:
        pd.DataFrame(allS).to_csv(a.out_summary, index=False)


if __name__ == '__main__':
    main()
