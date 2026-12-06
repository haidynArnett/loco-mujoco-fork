"""Human-side gait features from BVH files (LAFAN1 and MotionPersona SMPL-X skeleton).

Both datasets are Y-up and in centimetres. Positions are converted to metres and
resampled to 30 Hz before any feature is computed, so both datasets are measured
the same way.

Strides are delimited by successive maxima of d(t) = (left ankle - right ankle)
projected on the body's forward direction, i.e. successive moments when the left
foot is furthest in front (close to left heel strike, Zeni et al. 2008 style).
"""
import numpy as np

JOINTS = {
    'lafan1': dict(root='Hips', lhip='LeftUpLeg', rhip='RightUpLeg', lknee='LeftLeg', rknee='RightLeg',
                   lank='LeftFoot', rank='RightFoot', neck='Neck', head='Head',
                   lwri='LeftHand', rwri='RightHand', spine='Spine'),
    'smplx': dict(root='pelvis', lhip='left_hip', rhip='right_hip', lknee='left_knee', rknee='right_knee',
                  lank='left_ankle', rank='right_ankle', neck='neck', head='head',
                  lwri='left_wrist', rwri='right_wrist', spine='spine1'),
}
TARGET_FPS = 30.0
G = 9.81


def parse_bvh(path):
    with open(path, 'r') as f:
        text = f.read()
    hier, motion = text.split('MOTION', 1)
    names, parents, offsets, channels = [], [], [], []
    stack, pending = [], None
    for raw in hier.splitlines():
        s = raw.strip()
        if not s or s == 'HIERARCHY':
            continue
        if s.startswith('ROOT') or s.startswith('JOINT'):
            names.append(s.split()[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(np.zeros(3))
            channels.append([])
            pending = len(names) - 1
        elif s.startswith('End Site'):
            pending = -2
        elif s.startswith('{'):
            stack.append(pending)
        elif s.startswith('}'):
            stack.pop()
        elif s.startswith('OFFSET'):
            if stack[-1] >= 0:
                offsets[stack[-1]] = np.array([float(v) for v in s.split()[1:4]])
        elif s.startswith('CHANNELS'):
            channels[stack[-1]] = s.split()[2:]
    lines = motion.strip().splitlines()
    n_frames = int(lines[0].split(':')[1])
    frame_time = float(lines[1].split(':')[1])
    data = np.array(' '.join(lines[2:]).split(), dtype=np.float64)
    data = data.reshape(n_frames, -1)
    return names, parents, np.array(offsets), channels, frame_time, data


def _axis_mats(axis, ang_deg):
    a = np.radians(ang_deg)
    c, s = np.cos(a), np.sin(a)
    m = np.zeros((len(a), 3, 3))
    if axis == 'X':
        m[:, 0, 0] = 1; m[:, 1, 1] = c; m[:, 1, 2] = -s; m[:, 2, 1] = s; m[:, 2, 2] = c
    elif axis == 'Y':
        m[:, 1, 1] = 1; m[:, 0, 0] = c; m[:, 0, 2] = s; m[:, 2, 0] = -s; m[:, 2, 2] = c
    else:
        m[:, 2, 2] = 1; m[:, 0, 0] = c; m[:, 0, 1] = -s; m[:, 1, 0] = s; m[:, 1, 1] = c
    return m


def forward_kinematics(names, parents, offsets, channels, data, needed):
    """Global positions (cm) for the joints in `needed` and their ancestors."""
    keep = set()
    for n in needed:
        j = names.index(n)
        while j >= 0:
            keep.add(j)
            j = parents[j]
    F = data.shape[0]
    Rg, Pg = {}, {}
    col = 0
    for j, ch in enumerate(channels):
        vals = data[:, col:col + len(ch)]
        col += len(ch)
        if j not in keep:
            continue
        R = np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
        pos = None
        for i, c in enumerate(ch):
            if c.endswith('rotation'):
                R = R @ _axis_mats(c[0], vals[:, i])
        if parents[j] == -1:
            pos = np.zeros((F, 3))
            for i, c in enumerate(ch):
                if c.endswith('position'):
                    pos[:, 'XYZ'.index(c[0])] = vals[:, i]
            Rg[j], Pg[j] = R, pos
        else:
            p = parents[j]
            Rg[j] = Rg[p] @ R
            Pg[j] = Pg[p] + Rg[p] @ offsets[j]
    return {names[j]: Pg[j] for j in Pg}


def load_positions(path, kind):
    """Return dict of named joint trajectories in metres at 30 Hz, plus leg length (m)."""
    names, parents, offsets, channels, ft, data = parse_bvh(path)
    jm = JOINTS[kind]
    if kind == 'smplx':
        data = data[1:]  # frame 0 is an inserted T-pose in the MotionPersona SMPL-X BVH
    step = max(1, int(round((1.0 / ft) / TARGET_FPS)))
    data = data[::step]
    P = forward_kinematics(names, parents, offsets, channels, data, list(jm.values()))
    out = {k: P[v] / 100.0 for k, v in jm.items()}
    thigh = np.linalg.norm(offsets[names.index(jm['lknee'])])
    shank = np.linalg.norm(offsets[names.index(jm['lank'])])
    leg = (thigh + shank) / 100.0
    return out, leg, 1.0 / (ft * step)


def _smooth(x, w):
    if w <= 1:
        return x
    k = np.ones(w) / w
    pad = w // 2
    xp = np.pad(x, [(pad, w - 1 - pad)] + [(0, 0)] * (x.ndim - 1), mode='edge')
    if x.ndim == 1:
        return np.convolve(xp, k, mode='valid')
    return np.stack([np.convolve(xp[:, i], k, mode='valid') for i in range(x.shape[1])], axis=1)


def _peaks(x, min_dist, min_prom):
    """Local maxima at least min_dist apart whose prominence vs. the surrounding minima >= min_prom."""
    cand = np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]))[0] + 1
    keep = []
    for i in cand:
        lo = max(0, i - min_dist)
        hi = min(len(x), i + min_dist + 1)
        if x[i] < x[lo:hi].max():
            continue
        left_min = x[max(0, i - 2 * min_dist):i + 1].min()
        right_min = x[i:min(len(x), i + 2 * min_dist + 1)].min()
        if x[i] - max(left_min, right_min) < min_prom:
            continue
        if keep and i - keep[-1] < min_dist:
            continue
        keep.append(i)
    return np.array(keep, dtype=int)


def stride_features(P, leg, fps):
    up = np.array([0.0, 1.0, 0.0])
    root = P['root']
    right = P['rhip'] - P['lhip']
    right[:, 1] = 0
    right = _smooth(right, 5)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    fwd = np.cross(up, right)
    vel = np.gradient(_smooth(root, 5), axis=0) * fps
    vel[:, 1] = 0
    # sign check: forward must agree with the direction of travel on average for walking frames
    moving = np.linalg.norm(vel, axis=1) > 0.3
    flip = 1.0
    if moving.sum() > 10 and np.mean(np.sum(vel[moving] * fwd[moving], axis=1)) < 0:
        flip = -1.0
    fwd *= flip
    right *= flip
    heading = np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2]))

    d = np.sum((P['lank'] - P['rank']) * fwd, axis=1)
    d = _smooth(d, 3)
    min_dist = int(0.35 * fps)
    left_strikes = _peaks(d, min_dist, 0.10 * leg)
    right_strikes = _peaks(-d, min_dist, 0.10 * leg)

    def refine(idx, x):
        """Sub-frame peak time by parabolic interpolation (in frames)."""
        out = []
        for i in idx:
            if 0 < i < len(x) - 1:
                y0, y1, y2 = x[i - 1], x[i], x[i + 1]
                den = y0 - 2 * y1 + y2
                out.append(i + (0.5 * (y0 - y2) / den if den != 0 else 0.0))
            else:
                out.append(float(i))
        return np.array(out)

    left_t = refine(left_strikes, d)

    def pitch(vec):
        return np.degrees(np.arctan2(np.sum(vec * fwd, axis=1), vec[:, 1]))

    trunk = pitch(P['neck'] - root)
    pelvis_p = pitch(P['spine'] - root)
    upper_p = pitch(P['neck'] - P['spine'])
    headp = pitch(P['head'] - P['neck'])

    def knee_flex(h, k, a):
        u = k - h
        v = a - k
        cosang = np.sum(u * v, axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        return np.degrees(np.arccos(np.clip(cosang, -1, 1)))

    kl = knee_flex(P['lhip'], P['lknee'], P['lank'])
    kr = knee_flex(P['rhip'], P['rknee'], P['rank'])
    armL = np.sum((P['lwri'] - root) * fwd, axis=1)
    armR = np.sum((P['rwri'] - root) * fwd, axis=1)
    width = np.abs(np.sum((P['lank'] - P['rank']) * right, axis=1))

    rows = []
    for (a, b), (ta, tb) in zip(zip(left_strikes[:-1], left_strikes[1:]), zip(left_t[:-1], left_t[1:])):
        dur = (tb - ta) / fps
        seg = slice(a, b + 1)
        rh = root[seg][:, [0, 2]]
        chord = rh[-1] - rh[0]
        chord_len = np.linalg.norm(chord)
        path_len = np.sum(np.linalg.norm(np.diff(rh, axis=0), axis=1))
        fwd_mean = fwd[seg][:, [0, 2]].mean(axis=0)
        fwd_mean /= np.linalg.norm(fwd_mean) + 1e-9
        direction = np.degrees(np.arccos(np.clip(np.dot(chord / (chord_len + 1e-9), fwd_mean), -1, 1)))
        turn = np.degrees(abs(heading[b] - heading[a]))
        if chord_len > 1e-6:
            n = np.array([-chord[1], chord[0]]) / chord_len
            lateral = (rh - rh[0]) @ n
            sway = lateral.max() - lateral.min()
        else:
            sway = np.nan
        rs = right_strikes[(right_strikes > a) & (right_strikes < b)]
        w_events = [a] + list(rs[:1])
        rows.append(dict(
            t0=a / fps, dur=dur, cadence=120.0 / dur,
            stride_len=path_len, chord_len=chord_len, speed=path_len / dur,
            direction_deg=direction, turn_deg=turn,
            trunk_pitch=trunk[seg].mean(), head_pitch=headp[seg].mean(),
            pelvis_pitch=pelvis_p[seg].mean(), upper_pitch=upper_p[seg].mean(),
            knee_max=0.5 * (kl[seg].max() + kr[seg].max()),
            arm_swing=0.5 * (np.ptp(armL[seg]) + np.ptp(armR[seg])),
            step_width=width[w_events].mean(),
            sway=sway, bounce=np.ptp(root[seg][:, 1]),
            n_right_strikes=len(rs),
        ))
    for r in rows:
        r['stride_len_n'] = r['stride_len'] / leg
        r['speed_froude'] = r['speed'] / np.sqrt(G * leg)
        r['arm_swing_n'] = r['arm_swing'] / leg
        r['step_width_n'] = r['step_width'] / leg
        r['sway_n'] = r['sway'] / leg
        r['bounce_n'] = r['bounce'] / leg
        r['ok_shape'] = (0.6 <= r['dur'] <= 2.0) and (r['n_right_strikes'] == 1)
        r['forward'] = r['direction_deg'] < 30
        r['straight'] = r['turn_deg'] < 20
        r['walking'] = r['speed'] > 0.3
        r['clean'] = r['ok_shape'] and r['forward'] and r['straight'] and r['walking']
    total_time = len(root) / fps
    return rows, dict(total_s=total_time, leg=leg, flip=flip,
                      n_left=len(left_strikes), n_right=len(right_strikes))
