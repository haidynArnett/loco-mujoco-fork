"""Retarget human BVH walking to the LocoMuJoCo Unitree H1 model (no SMPL body model needed).  Version 2.

Pipeline
1. Read a BVH, run forward kinematics, keep 16 keypoints, convert to metres, resample to `fps`, map BVH Y-up to
   MuJoCo Z-up with a proper rotation (x,y,z)->(z,x,y), and scale the whole body by H1_LEG / human_leg so that stride
   length measured in leg lengths is preserved.
2. Damped-least-squares IK on the H1 model, frame by frame, warm-started from the previous frame. Targets:
   hip-centre position (xy strong, z weak), pelvis orientation (yaw from the hip line, pitch/roll from the hip->neck
   trunk line, because H1 has no spine), torso heading (shoulder line, yaw only), thigh / shank / upper-arm / forearm
   directions, ankle angle (human plantarflexion relative to its stance median, levelled in a second pass), and
   bend-dependent regularisation of hip rotation and shoulder yaw (only when the limb is straight and the angle is
   unobservable).
3. Contact pass: from a free (contact-less) solution and the human stance flags, each foot gets a continuous xy target
   (pinned during stance, cosine-blended in and out over a few frames), a floor contact for the lowest sole corner,
   a level-sole (no roll) term during stance, and a minimum swing clearance that rises to 2.5 cm mid-swing.
4. qvel from mj_differentiatePos (MuJoCo convention: free-joint linear velocity in world frame, angular in body frame).
IK-only joint-range narrowing (the MJCF itself is unchanged): no elbow hyper-extension, shoulder yaw within +-90 deg,
and at least 6 deg shoulder abduction so the arms do not pass through the thighs.
Output arrays follow LocoMuJoCo's H1 layout (qpos 26, qvel 25, 20 joint names starting with 'root').
"""
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
H1_LEG = 0.8          # thigh 0.4 m + shank 0.4 m in the LocoMuJoCo H1 MJCF
SOLE = np.array([0.055, 0.0, -0.07])   # sole centre in the ankle-link frame (foot spans x -0.065..0.175, y +-0.04, z -0.07)
SOLE_HEEL = np.array([-0.065, 0.0, -0.07])
SOLE_TOE = np.array([0.175, 0.0, -0.07])
SOLE_CORNERS = np.array([[-0.065, 0.04, -0.07], [-0.065, -0.04, -0.07], [0.175, 0.04, -0.07], [0.175, -0.04, -0.07]])

SKELETONS = {
    'lafan1': dict(lhip='LeftUpLeg', rhip='RightUpLeg', lknee='LeftLeg', rknee='RightLeg', lank='LeftFoot',
                   rank='RightFoot', ltoe='LeftToe', rtoe='RightToe', neck='Neck', head='Head', lsho='LeftArm',
                   rsho='RightArm', lelb='LeftForeArm', relb='RightForeArm', lwri='LeftHand', rwri='RightHand'),
    'style100': dict(lhip='LeftHip', rhip='RightHip', lknee='LeftKnee', rknee='RightKnee', lank='LeftAnkle',
                     rank='RightAnkle', ltoe='LeftToe', rtoe='RightToe', neck='Neck', head='Head', lsho='LeftShoulder',
                     rsho='RightShoulder', lelb='LeftElbow', relb='RightElbow', lwri='LeftWrist', rwri='RightWrist'),
    'smplx': dict(lhip='left_hip', rhip='right_hip', lknee='left_knee', rknee='right_knee', lank='left_ankle',
                  rank='right_ankle', ltoe='left_foot', rtoe='right_foot', neck='neck', head='head', lsho='left_shoulder',
                  rsho='right_shoulder', lelb='left_elbow', relb='right_elbow', lwri='left_wrist', rwri='right_wrist'),
}
H1_JOINTS = ['root', 'hip_rotation_l', 'hip_adduction_l', 'hip_flexion_l', 'knee_angle_l', 'ankle_angle_l',
             'hip_rotation_r', 'hip_adduction_r', 'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r', 'back_bkz',
             'l_arm_shy', 'l_arm_shx', 'l_arm_shz', 'left_elbow', 'r_arm_shy', 'r_arm_shx', 'r_arm_shz', 'right_elbow']


# ----------------------------------------------------------------------------- human side
def load_human(bvh_path, kind, fps=30.0, frame_range=None, analysis_dir=None):
    """Keypoints (dict name -> (T,3) metres, MuJoCo Z-up) scaled to H1 leg length, plus metadata."""
    sys.path.insert(0, analysis_dir or HERE)
    import gait2 as gait
    names, parents, offsets, channels, ft, data = gait.parse_bvh(bvh_path)
    if kind == 'smplx':
        data = data[1:]                      # inserted T-pose frame
    if frame_range is not None:
        data = data[frame_range[0]:frame_range[1]]
    step = max(1, int(round((1.0 / ft) / fps)))
    data = data[::step]
    jm = SKELETONS[kind]
    P = gait.forward_kinematics(names, parents, offsets, channels, data, list(jm.values()))
    leg = (np.linalg.norm(offsets[names.index(jm['lknee'])]) + np.linalg.norm(offsets[names.index(jm['lank'])])) / 100.0
    s = H1_LEG / leg
    K = {}
    for k, v in jm.items():
        p = P[v] / 100.0
        K[k] = s * np.stack([p[:, 2], p[:, 0], p[:, 1]], axis=1)   # BVH (x,y,z) Y-up -> MuJoCo (z,x,y) Z-up
    K['hipc'] = 0.5 * (K['lhip'] + K['rhip'])
    ground = np.percentile(np.minimum(K['ltoe'][:, 2], K['rtoe'][:, 2]), 2)
    for k in K:
        K[k] = K[k] - np.array([0.0, 0.0, ground])
    meta = dict(source=os.path.basename(bvh_path), kind=kind, scale=s, human_leg=leg, fps=1.0 / (ft * step),
                n_frames=len(data))
    return K, meta


def human_stance(K, fps, h_thr=0.05, v_thr=0.35):
    """Per-foot stance flags from the scaled human toe/ankle height and toe horizontal speed."""
    out = {}
    for side in ('l', 'r'):
        toe, ank = K[side + 'toe'], K[side + 'ank']
        h = np.minimum(toe[:, 2], ank[:, 2] - 0.05)
        v = np.linalg.norm(np.gradient(toe[:, :2], axis=0) * fps, axis=1)
        st = (h < h_thr) & (v < v_thr)
        st = st.copy()
        for i in range(1, len(st) - 1):          # remove single-frame flickers
            if st[i - 1] == st[i + 1] != st[i]:
                st[i] = st[i - 1]
        out[side] = st
    return out


def segments(flags):
    """Inclusive (start, end) index pairs of True runs."""
    f = np.concatenate([[False], flags.astype(bool), [False]])
    d = np.diff(f.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def human_ankle_angle(K, side):
    """Angle (rad) between the human shank (knee->ankle) and foot (ankle->toe) vectors; smaller = more plantarflexed."""
    s = K[side + 'ank'] - K[side + 'knee']
    f = K[side + 'toe'] - K[side + 'ank']
    s = s / np.linalg.norm(s, axis=1, keepdims=True)
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    return np.arccos(np.clip(np.sum(s * f, axis=1), -1, 1))


def foot_pitch_calibration(K, stance):
    """Neutral human shank-foot angle per side = its median during stance (foot flat, ankle near neutral)."""
    cal = {}
    for side in ('l', 'r'):
        ang = human_ankle_angle(K, side)
        cal[side] = float(np.median(ang[stance[side]])) if stance[side].any() else float(np.median(ang))
    return cal


# ----------------------------------------------------------------------------- robot side
def _skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def _rotvec_from_mat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


class H1Retargeter:
    W = dict(hipc=6.0, hipc_z=2.0, hipc_z_contact=0.0, pelvis=3.0, torso=1.0, thigh=2.0, shank=2.0, ankle=1.5,
             uarm=0.6, farm=0.4, yaw_reg=0.05, foot_xy=15.0, foot_z=15.0, foot_roll=2.0, clear=15.0)
    H1_HIPC_Z = 0.871     # hip-pitch midpoint height when H1 stands straight with soles on the floor
    BLEND = 5             # frames of cosine blending into / out of a stance pin
    CLEAR_MAX = 0.025     # minimum mid-swing clearance of the lowest sole corner (m)
    J = H1_JOINTS[1:]
    DOF = {n: 6 + i for i, n in enumerate(H1_JOINTS[1:])}

    def __init__(self, xml_path):
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)
        m = self.m
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
        assert names == H1_JOINTS, names
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.b = {k: bid(v) for k, v in dict(
            pelvis='pelvis', torso='torso_link',
            lhip='left_hip_pitch_link', lknee='left_knee_link', lank='left_ankle_link',
            rhip='right_hip_pitch_link', rknee='right_knee_link', rank='right_ankle_link',
            lsho='left_shoulder_roll_link', lelb='left_elbow_link',
            rsho='right_shoulder_roll_link', relb='right_elbow_link').items()}
        self.hand_off = np.array([0.3, 0.0, 0.0])   # hand_mimic site in the elbow-link frame
        self.mjcf_lo = m.jnt_range[1:, 0].copy()
        self.mjcf_hi = m.jnt_range[1:, 1].copy()
        self.lo, self.hi = self.mjcf_lo.copy(), self.mjcf_hi.copy()
        j = self.J
        # H1 elbow: q = 0 is an 87-degree bend, q ~ +1.52 rad is a straight arm, larger q is hyper-extension
        self.hi[j.index('left_elbow')] = 1.52
        self.hi[j.index('right_elbow')] = 1.52
        self.lo[j.index('l_arm_shz')], self.hi[j.index('l_arm_shz')] = -1.3, np.pi / 2
        self.lo[j.index('r_arm_shz')], self.hi[j.index('r_arm_shz')] = -np.pi / 2, 1.3
        # keep the arms at least 6 deg away from the body so hands/forearms do not pass through the thighs
        self.lo[j.index('l_arm_shx')] = np.radians(6.0)
        self.hi[j.index('r_arm_shx')] = -np.radians(6.0)
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))

    # -- kinematic helpers
    def _fk(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def _pt(self, body, local=None):
        R = self.d.xmat[body].reshape(3, 3)
        p = self.d.xpos[body] + (R @ local if local is not None else 0.0)
        mujoco.mj_jac(self.m, self.d, self.jacp, self.jacr, p, body)
        return p, self.jacp.copy(), self.jacr.copy()

    def _dir_row(self, A, B, target):
        (pa, ja, _), (pb, jb, _) = A, B
        a = pb - pa
        L = np.linalg.norm(a)
        dvec = a / L
        J = (np.eye(3) - np.outer(dvec, dvec)) / L @ (jb - ja)
        return target - dvec, J

    def _lowest_corner(self, side):
        b = self.b[side + 'ank']
        R = self.d.xmat[b].reshape(3, 3)
        pts = self.d.xpos[b] + SOLE_CORNERS @ R.T
        i = int(np.argmin(pts[:, 2]))
        mujoco.mj_jac(self.m, self.d, self.jacp, self.jacr, pts[i], b)
        return pts[i], self.jacp.copy()

    def sole(self, q, side, local=SOLE):
        self._fk(q)
        b = self.b[side + 'ank']
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ local

    def corners(self, q, side):
        self._fk(q)
        b = self.b[side + 'ank']
        return self.d.xpos[b] + SOLE_CORNERS @ self.d.xmat[b].reshape(3, 3).T

    def lowest_point(self, q):
        return min(self.corners(q, s)[:, 2].min() for s in ('l', 'r'))

    def foot_pitch(self, q, side):
        """Sole pitch (rad), + = toe down."""
        self._fk(q)
        fx = self.d.xmat[self.b[side + 'ank']].reshape(3, 3)[:, 0]
        return float(np.arcsin(np.clip(-fx[2], -1, 1)))

    # -- one IK frame
    def solve(self, q, T, F=None, iters=25, lam=1e-2, tol=1e-5):
        m = self.m
        for _ in range(iters):
            self._fk(q)
            rows, Js, ws = [], [], []

            def add(e, J, w):
                rows.append(np.atleast_1d(e)); Js.append(np.atleast_2d(J)); ws.append(np.full(np.size(e), w))

            # hip centre position (z weak; with floor contacts active it is weaker still)
            pl, jl, _ = self._pt(self.b['lhip'])
            pr, jr, _ = self._pt(self.b['rhip'])
            ehc = T['hipc'] - 0.5 * (pl + pr)
            jhc = 0.5 * (jl + jr)
            add(ehc[:2], jhc[:2], self.W['hipc'])
            add(ehc[2:], jhc[2:], self.W['hipc_z_contact'] if F else self.W['hipc_z'])
            # pelvis orientation
            Rcur = self.d.xmat[self.b['pelvis']].reshape(3, 3)
            mujoco.mj_jacBody(m, self.d, self.jacp, self.jacr, self.b['pelvis'])
            add(_rotvec_from_mat(T['R_pelvis'] @ Rcur.T), self.jacr.copy(), self.W['pelvis'])
            # torso heading only: signed angle between horizontal torso y axis and horizontal shoulder line
            a = self.d.xmat[self.b['torso']].reshape(3, 3)[:, 1]
            t_ = T['torso_y']
            ang = np.arctan2(a[0] * t_[1] - a[1] * t_[0], a[0] * t_[0] + a[1] * t_[1])
            mujoco.mj_jacBody(m, self.d, self.jacp, self.jacr, self.b['torso'])
            add(ang, self.jacr[2:3].copy(), self.W['torso'])
            for s in ('l', 'r'):
                hip, knee, ank = self._pt(self.b[s + 'hip']), self._pt(self.b[s + 'knee']), self._pt(self.b[s + 'ank'])
                e, J = self._dir_row(hip, knee, T[s + 'thigh']); add(e, J, self.W['thigh'])
                e, J = self._dir_row(knee, ank, T[s + 'shank']); add(e, J, self.W['shank'])
                dof = self.DOF['ankle_angle_' + s]
                ja = np.zeros((1, m.nv)); ja[0, dof] = 1.0
                add(T[s + 'ankle'] - q[1 + dof], ja, self.W['ankle'])
                # bend-dependent yaw regularisation: only a straight limb leaves its axial rotation unobservable
                kdof = self.DOF['knee_angle_' + s]
                rdof = self.DOF['hip_rotation_' + s]
                wk = self.W['yaw_reg'] * np.cos(np.clip(q[1 + kdof], 0, np.pi / 2)) ** 2
                jr_ = np.zeros((1, m.nv)); jr_[0, rdof] = 1.0
                add(-q[1 + rdof], jr_, wk)
                edof = self.DOF['left_elbow' if s == 'l' else 'right_elbow']
                ydof = self.DOF['l_arm_shz' if s == 'l' else 'r_arm_shz']
                bend = np.clip(1.518 - q[1 + edof], 0, np.pi / 2)
                we = self.W['yaw_reg'] * np.cos(bend) ** 2
                js_ = np.zeros((1, m.nv)); js_[0, ydof] = 1.0
                add(-q[1 + ydof], js_, we)
                sho, elb = self._pt(self.b[s + 'sho']), self._pt(self.b[s + 'elb'])
                hand = self._pt(self.b[s + 'elb'], self.hand_off)
                e, J = self._dir_row(sho, elb, T[s + 'uarm']); add(e, J, self.W['uarm'])
                e, J = self._dir_row(elb, hand, T[s + 'farm']); add(e, J, self.W['farm'])
                if F:
                    f = F[s]
                    if f['w_xy'] > 0:
                        p, jp, _ = self._pt(self.b[s + 'ank'], SOLE)
                        add(f['xy'] - p[:2], jp[:2], self.W['foot_xy'] * f['w_xy'])
                    pc, jc = self._lowest_corner(s)
                    if f['w_z'] > 0:
                        add(-pc[2], jc[2:3], self.W['foot_z'] * f['w_z'])
                        yf = self.d.xmat[self.b[s + 'ank']].reshape(3, 3)[:, 1]
                        mujoco.mj_jacBody(m, self.d, self.jacp, self.jacr, self.b[s + 'ank'])
                        add(-yf[2], (-_skew(yf) @ self.jacr)[2:3], self.W['foot_roll'] * f['w_z'])
                    floor_min = max(f['clear'], 0.0) if f['w_z'] < 1.0 else 0.0
                    if pc[2] < floor_min:              # swing clearance, and no floor penetration at any time
                        add(floor_min - pc[2], jc[2:3], self.W['clear'])
            e = np.concatenate(rows)
            J = np.concatenate(Js)
            w = np.concatenate(ws)
            JW = J.T * w
            dq = np.linalg.solve(JW @ J + lam * np.eye(m.nv), JW @ e)
            q_new = q.copy()
            mujoco.mj_integratePos(m, q_new, dq, 1.0)
            q_new[7:] = np.clip(q_new[7:], self.lo, self.hi)
            q = q_new
            if np.linalg.norm(dq) < tol:
                break
        return q

    # -- whole clip
    def _targets(self, K):
        T_len = len(K['hipc'])
        lat = _unit(K['lhip'] - K['rhip'])
        trunk = _unit(K['neck'] - K['hipc'])
        fwd = _unit(np.cross(lat, trunk))
        up = np.cross(fwd, lat)
        R_pel = np.stack([fwd, lat, up], axis=2)              # columns x=fwd, y=left, z=up
        torso_y = _unit(K['lsho'] - K['rsho'])
        hz_off = self.H1_HIPC_Z - np.percentile(K['hipc'][:, 2], 95)
        tgt = []
        for t in range(T_len):
            T = dict(hipc=K['hipc'][t] + np.array([0.0, 0.0, hz_off]), R_pelvis=R_pel[t], torso_y=torso_y[t])
            for s in ('l', 'r'):
                T[s + 'thigh'] = _unit(K[s + 'knee'][t] - K[s + 'hip'][t])
                T[s + 'shank'] = _unit(K[s + 'ank'][t] - K[s + 'knee'][t])
                T[s + 'uarm'] = _unit(K[s + 'elb'][t] - K[s + 'sho'][t])
                T[s + 'farm'] = _unit(K[s + 'wri'][t] - K[s + 'elb'][t])
            tgt.append(T)
        return tgt, R_pel, hz_off

    def _run(self, tgt, R_pel0, q0, ank_raw, ank_off, F=None, verbose=False):
        n = len(tgt)
        Q = np.zeros((n, self.m.nq))
        lo_a, hi_a = self.mjcf_lo[self.J.index('ankle_angle_l')], self.mjcf_hi[self.J.index('ankle_angle_l')]
        for t in range(n):
            for s in ('l', 'r'):    # clip once, after the calibration offset
                tgt[t][s + 'ankle'] = float(np.clip(ank_raw[s][t] + ank_off[s], lo_a, hi_a))
        q = q0.copy()
        q = self.solve(q, tgt[0], F[0] if F else None, iters=200)
        for t in range(n):
            q = self.solve(q, tgt[t], F[t] if F else None, iters=40 if F else 25)
            Q[t] = q
            if verbose and t % 1000 == 0:
                print(f'  frame {t}/{n}', flush=True)
        return Q

    def _foot_schedule(self, Q_free, stance):
        """Per-frame contact terms for each foot from the free solution and the human stance flags."""
        n, k = len(Q_free), self.BLEND
        F = [{'l': None, 'r': None} for _ in range(n)]
        for s in ('l', 'r'):
            p_free = np.array([self.sole(q, s)[:2] for q in Q_free])
            xy = p_free.copy()
            w_z = np.zeros(n)
            clear = np.zeros(n)
            segs = segments(stance[s])
            for (a, b) in segs:
                L = p_free[min(a + 2, b)]
                xy[a:b + 1] = L
                for i in range(1, k + 1):           # blend into the pin before touch-down, out of it after lift-off
                    al = 0.5 * (1 - np.cos(np.pi * (k - i + 1) / (k + 1)))
                    if a - i >= 0:
                        xy[a - i] = al * L + (1 - al) * xy[a - i]
                    if b + i < n:
                        xy[b + i] = al * L + (1 - al) * xy[b + i]
                w_z[a:b + 1] = 1.0
                ramp = [1 / 3, 2 / 3]                 # contact weight fades in/out over the first/last frames
                for i, r_ in enumerate(ramp):
                    if b - a >= 2 * len(ramp):
                        w_z[a + i] = r_
                        w_z[b - i] = r_
            for (a0, b0), (a1, b1) in zip(segs[:-1], segs[1:]):
                swing = np.arange(b0 + 1, a1)
                if len(swing) >= 3:
                    ph = (swing - b0) / (a1 - b0)
                    clear[swing] = self.CLEAR_MAX * np.sin(np.pi * ph)
            for t in range(n):
                F[t][s] = dict(xy=xy[t], w_xy=1.0, w_z=w_z[t], clear=clear[t])
        return F

    def retarget(self, K, fps, use_contacts=True, verbose=False):
        stance = human_stance(K, fps)
        cal = foot_pitch_calibration(K, stance)
        ank_raw = {s: cal[s] - human_ankle_angle(K, s) for s in ('l', 'r')}   # H1 ankle: + = toe down
        tgt, R_pel, hz_off = self._targets(K)
        q0 = self.m.qpos0.copy()
        q0[:3] = K['hipc'][0] + np.array([0, 0, hz_off + 0.1742])
        mujoco.mju_mat2Quat(q0[3:7], R_pel[0].reshape(-1))
        # flat-foot frames for the ankle levelling: toe down and ankle at its stance-low height
        flat = {}
        for s in ('l', 'r'):
            ah = K[s + 'ank'][:, 2]
            low = np.percentile(ah[stance[s]], 20) if stance[s].any() else np.percentile(ah, 5)
            flat[s] = stance[s] & (ah < low + 0.015)
        off = {'l': 0.0, 'r': 0.0}
        Q = self._run(tgt, R_pel[0], q0, ank_raw, off, verbose=verbose)                 # pass A1 (free)
        for s in ('l', 'r'):
            if flat[s].any():
                off[s] = -float(np.median([self.foot_pitch(q, s) for q in Q[flat[s]]]))
        Q = self._run(tgt, R_pel[0], q0, ank_raw, off, verbose=verbose)                 # pass A2 (free, levelled)
        if use_contacts:
            F = self._foot_schedule(Q, stance)
            Q = self._run(tgt, R_pel[0], Q[0], ank_raw, off, F=F, verbose=verbose)     # pass B (contacts)
            Q = self.smooth(Q, sigma=1.0)       # remove frame-to-frame IK jitter (zero-phase)
            Q = self.lift(Q)                    # then take out any remaining floor penetration
        V = self.velocities(Q, fps)
        return Q, V, dict(stance_l=stance['l'], stance_r=stance['r'], foot_cal=cal, ankle_offset=off,
                          flat_l=flat['l'], flat_r=flat['r'])

    @staticmethod
    def _gauss(x, sigma):
        r = int(np.ceil(3 * sigma))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        k /= k.sum()
        xp = np.pad(x, [(r, r)] + [(0, 0)] * (x.ndim - 1), mode='reflect')
        return np.stack([np.convolve(xp[:, i], k, mode='valid') for i in range(x.shape[1])], axis=1)

    def smooth(self, Q, sigma=1.0):
        Q = Q.copy()
        Q[:, :3] = self._gauss(Q[:, :3], sigma)
        Q[:, 7:] = np.clip(self._gauss(Q[:, 7:], sigma), self.lo, self.hi)
        qt = Q[:, 3:7].copy()
        for t in range(1, len(qt)):                 # sign-continuous quaternions before filtering
            if np.dot(qt[t], qt[t - 1]) < 0:
                qt[t] = -qt[t]
        qt = self._gauss(qt, sigma)
        Q[:, 3:7] = qt / np.linalg.norm(qt, axis=1, keepdims=True)
        return Q

    def lift(self, Q, k=2):
        """Raise frames whose lowest sole corner is below the floor (dilated and smoothed, no jumps)."""
        Q = Q.copy()
        low = np.array([self.lowest_point(q) for q in Q])
        lift = np.maximum(0.0, -low)
        pad = np.pad(lift, k, mode='edge')
        lift = np.array([pad[i:i + 2 * k + 1].max() for i in range(len(lift))])
        lift = self._gauss(lift[:, None], 1.0)[:, 0]
        Q[:, 2] += lift
        return Q

    def velocities(self, Q, fps):
        V = np.zeros((len(Q), self.m.nv))
        for t in range(len(Q)):
            a, b = max(0, t - 1), min(len(Q) - 1, t + 1)
            if b > a:
                mujoco.mj_differentiatePos(self.m, V[t], (b - a) / fps, Q[a], Q[b])
        return V


def save_npz(path, Q, V, fps, meta, extra=None):
    out = dict(qpos=Q.astype(np.float32), qvel=V.astype(np.float32), joint_names=np.array(H1_JOINTS),
               frequency=np.array(float(fps)), split_points=np.array([0, len(Q)], dtype=np.int64),
               source=np.array(meta['source']), scale=np.array(meta['scale']))
    if extra:
        out.update(extra)
    np.savez(path, **out)
