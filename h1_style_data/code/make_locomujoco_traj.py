#!/usr/bin/env python
"""
make_locomujoco_traj.py -- turn retargeted Unitree H1 clips (qpos/qvel .npz) into a LocoMuJoCo Trajectory file.

Input (one or more .npz files, read with numpy allow_pickle=False; only these keys are read):
    qpos         float (T, 26)  free joint 'root' [x, y, z, qw, qx, qy, qz] (MuJoCo Z-up, metres)
                                followed by the 19 H1 hinge angles (radians)
    qvel         float (T, 25)  MuJoCo convention: root linear velocity (world frame), root angular velocity
                                (body frame), then the 19 joint velocities
    joint_names  str   (20,)    'root' + 19 hinge names, in the same order as the columns of qpos / qvel
    frequency    float scalar   sampling rate in Hz (e.g. 30)
    split_points int   (K+1,)   optional, [0, end_of_clip_1, ..., T]; without it the whole file is one clip

    A frame range can be appended to a path:  clip.npz@0:2000   or   clip.npz@0:2000,3000:4000  (one clip per range)

Output: a LocoMuJoCo `Trajectory` written with `Trajectory.save(path)`; load it with `Trajectory.load(path)` and pass it
to `ImitationFactory.make(..., custom_dataset_conf=CustomDatasetConf(traj))`.

Report (--report, optional): a JSON file with the settings, the checks described below, the inputs and the output.
File paths in it are relative to the report's folder ('/' separators) when the file lies inside that folder, otherwise
bare file names, so the report holds no absolute paths, drive letters or '..'. A report written in a home or temp
folder or above one (a drive root, C:/Users, /home, /home/<name>, /mnt/c/Users/<name>, /tmp, /var/folders) holds only
bare file names, and so does a path through a folder named 'Users', 'home', 'AppData', 'Temp' or 'tmp' or whose name
contains the user name, so no user name or machine folder gets in. File names are kept as given (you chose them); a
folder name that would show the user or the machine (e.g. an --env-kwargs value that is the home folder) is written as
'<dir>'. A Windows long-path or device prefix does not change this. Strings in --env-kwargs (keys and values) count as
paths only when they are absolute, start with a drive letter or '~', have a '..' part, or name an existing file or
folder; other strings (e.g. 'walk/neutral') are kept as typed.

What the script does (default settings):
    1. reads every clip and checks shapes, finiteness, frequency and split_points;
    2. checks the joint names against the H1 env model (built by LocoMuJoCo itself, MJCF from loco-mujoco-models)
       and reorders the qpos/qvel columns into the model order (missing joints are an error, because LocoMuJoCo
       would silently fill them with zeros);
    3. normalises the root quaternion (scalar first) and makes its sign continuous within each clip;
    4. resamples every clip to the env control frequency 1/env.dt (100 Hz for UnitreeH1 and MjxUnitreeH1) with a
       cubic spline for positions/velocities and SLERP for the root quaternion (exact time grid, k / f_out);
    5. computes the model kinematics for every frame (xpos, xquat, cvel, subtree_com, site_xpos, site_xmat) with
       LocoMuJoCo's own ExtendTrajData callback, i.e. exactly what the built-in LAFAN1/AMASS pipelines do.
       The custom-dataset path of the fork does NOT do this (extend_motion is commented out in
       ImitationFactory.get_custom_dataset), but MimicReward(sites_for_mimic=...) and the validation metrics in
       conf.yaml read site/body data from the trajectory, so a qpos/qvel-only trajectory is not enough there;
    6. concatenates the clips (split_points are built from the actual clip lengths), saves, reloads and checks.

    Because the saved frequency equals 1/env.dt, the env's TrajectoryHandler does not interpolate again.
    As in LocoMuJoCo's own datasets, the stored root x, y are relative to the first frame of each clip (the replay
    subtracts them); z, orientation and joint angles are unchanged. Arrays are stored as float32 (JAX default).

Checks that only report (unless asked otherwise): joint angles outside the MJCF joint ranges
(--joint-range warn|clip|error) and the consistency of qvel with finite differences of qpos
(--recompute-qvel replaces qvel by central differences computed with mujoco.mj_differentiatePos).

Example:
    python make_locomujoco_traj.py walk1_subject1.npz@0:2000,3000:4000 -o my_h1_traj.npz
    python make_locomujoco_traj.py clipA.npz clipB.npz clipC.npz -o my_h1_traj.npz --report my_h1_traj_report.json
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__version__ = "1.0"

REQUIRED_KEYS = ("qpos", "qvel", "joint_names", "frequency")
DEFAULT_ENV = "UnitreeH1"
TAG = "[make_locomujoco_traj]"

# MuJoCo joint types (mujoco.mjtJoint): FREE=0, BALL=1, SLIDE=2, HINGE=3
_JNT_FREE, _JNT_BALL, _JNT_SLIDE, _JNT_HINGE = 0, 1, 2, 3
_JNT_DIMS = {_JNT_FREE: (7, 6), _JNT_BALL: (4, 3), _JNT_SLIDE: (1, 1), _JNT_HINGE: (1, 1)}

_RANGE_RE = re.compile(r"^\d*:\d*(,\d*:\d*)*$")


def log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


# --------------------------------------------------------------------------------------------------------------------
# reading the input files
# --------------------------------------------------------------------------------------------------------------------

@dataclass
class Clip:
    name: str
    qpos: np.ndarray            # (T, nq_in) float64, columns in input order
    qvel: np.ndarray            # (T, nv_in) float64
    joint_names: List[str]      # input joint order
    frequency: float


def parse_input_spec(spec: str) -> Tuple[str, Optional[List[Tuple[Optional[int], Optional[int]]]]]:
    """'file.npz' -> (file.npz, None); 'file.npz@0:2000,3000:' -> (file.npz, [(0, 2000), (3000, None)])."""
    if "@" in spec:
        path, _, ranges = spec.rpartition("@")
        if path and _RANGE_RE.match(ranges):
            out = []
            for part in ranges.split(","):
                a, b = part.split(":")
                out.append((int(a) if a else None, int(b) if b else None))
            return path, out
    return spec, None


def _read_key(npz, key: str, path: str) -> np.ndarray:
    try:
        return np.asarray(npz[key])
    except ValueError as e:  # object arrays cannot be read with allow_pickle=False
        raise ValueError(f"{path}: key '{key}' is stored as a Python object array. Save it as a plain numeric or "
                         f"string array (e.g. np.asarray(x, dtype=float) / np.asarray(names, dtype=str)).") from e


def load_clips(spec: str) -> List[Clip]:
    """Reads one input file (optionally with frame ranges) and returns its clips."""
    path, ranges = parse_input_spec(spec)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"input file not found: {path}")

    with np.load(path, allow_pickle=False) as npz:
        missing = [k for k in REQUIRED_KEYS if k not in npz.files]
        if missing:
            raise KeyError(f"{path}: missing key(s) {missing}; found {sorted(npz.files)}")
        qpos = _read_key(npz, "qpos", path).astype(np.float64)
        qvel = _read_key(npz, "qvel", path).astype(np.float64)
        names = [str(n) for n in _read_key(npz, "joint_names", path).reshape(-1).tolist()]
        freq = _read_key(npz, "frequency", path).astype(np.float64).reshape(-1)
        split_points = None
        if "split_points" in npz.files:
            try:
                split_points = np.asarray(npz["split_points"]).reshape(-1).astype(np.int64)
            except (ValueError, TypeError):
                log(f"WARNING {path}: 'split_points' is not a plain integer array -> ignored (one clip per file).")

    if qpos.ndim != 2 or qvel.ndim != 2:
        raise ValueError(f"{path}: qpos and qvel must be 2-D (T, n); got {qpos.shape} and {qvel.shape}")
    if qpos.shape[0] != qvel.shape[0]:
        raise ValueError(f"{path}: qpos has {qpos.shape[0]} frames but qvel has {qvel.shape[0]}")
    if freq.size != 1 or not np.isfinite(freq[0]) or freq[0] <= 0:
        raise ValueError(f"{path}: 'frequency' must be one positive number, got {freq}")
    for key, arr in (("qpos", qpos), ("qvel", qvel)):
        bad = ~np.isfinite(arr)
        if bad.any():
            rows = np.unique(np.nonzero(bad)[0])
            raise ValueError(f"{path}: {key} contains NaN/inf in {rows.size} frame(s), first ones: {rows[:10].tolist()}")
    n_frames = qpos.shape[0]
    frequency = float(freq[0])

    # clip boundaries stored in the file
    if split_points is not None:
        sp = split_points
        if sp.size < 2 or sp[0] != 0 or sp[-1] != n_frames or np.any(np.diff(sp) <= 0):
            raise ValueError(f"{path}: invalid split_points {sp.tolist()} for {n_frames} frames; expected strictly "
                             f"increasing values starting at 0 and ending at the number of frames ({n_frames}). "
                             f"(Note: the official tutorial 10_creating_custom_traj.py keeps [0, N_steps] after "
                             f"dropping the first and last frame, which is off by two.)")
        file_bounds = [(int(a), int(b)) for a, b in zip(sp[:-1], sp[1:])]
    else:
        file_bounds = [(0, n_frames)]

    base = os.path.basename(path)
    if ranges is None:
        bounds = file_bounds
        names_out = [base if len(file_bounds) == 1 else f"{base}#clip{i}" for i in range(len(file_bounds))]
    else:
        bounds, names_out = [], []
        for a, b in ranges:
            a = 0 if a is None else a
            b = n_frames if b is None else b
            if not (0 <= a < b <= n_frames):
                raise ValueError(f"{path}: frame range {a}:{b} is outside [0, {n_frames}]")
            if not any(fa <= a and b <= fb for fa, fb in file_bounds):
                raise ValueError(f"{path}: frame range {a}:{b} crosses a clip boundary of the file's split_points")
            bounds.append((a, b))
            names_out.append(f"{base}[{a}:{b}]")

    clips = []
    for (a, b), name in zip(bounds, names_out):
        if b - a < 2:
            raise ValueError(f"{name}: a clip needs at least 2 frames (got {b - a})")
        clips.append(Clip(name=name, qpos=qpos[a:b].copy(), qvel=qvel[a:b].copy(), joint_names=list(names),
                          frequency=frequency))
    return clips


# --------------------------------------------------------------------------------------------------------------------
# environment / model information
# --------------------------------------------------------------------------------------------------------------------

def make_env(env_name: str, env_kwargs: Optional[Dict] = None):
    """Creates the LocoMuJoCo env whose MuJoCo model defines joint order, kinematics and control frequency."""
    import loco_mujoco  # noqa: F401  (registers the environments)
    from loco_mujoco.environments import LocoEnv

    if env_name not in LocoEnv.registered_envs:
        raise KeyError(f"unknown LocoMuJoCo env '{env_name}'")
    env_kwargs = dict(env_kwargs or {})
    env_kwargs.setdefault("headless", True)
    env_kwargs["th_params"] = dict(random_start=False, fixed_start_conf=(0, 0))
    return LocoEnv.registered_envs[env_name](**env_kwargs)


@dataclass
class ModelJoints:
    names: List[str]
    types: np.ndarray        # int
    qposadr: np.ndarray
    dofadr: np.ndarray
    limited: np.ndarray      # bool
    ranges: np.ndarray       # (njnt, 2)
    nq: int
    nv: int

    @property
    def free_joint_ids(self) -> List[int]:
        return [i for i, t in enumerate(self.types) if t == _JNT_FREE]


def model_joints(model) -> ModelJoints:
    import mujoco
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    types = np.array([int(t) for t in model.jnt_type])
    ranges = np.array(model.jnt_range, dtype=np.float64).reshape(-1, 2)
    if hasattr(model, "jnt_limited"):
        limited = np.array(model.jnt_limited, dtype=bool).reshape(-1)
    else:
        limited = ranges[:, 0] < ranges[:, 1]
    mj = ModelJoints(names=names, types=types, qposadr=np.array(model.jnt_qposadr), dofadr=np.array(model.jnt_dofadr),
                     limited=limited, ranges=ranges, nq=int(model.nq), nv=int(model.nv))
    # the trajectory layout of LocoMuJoCo is "joints in model order"; make sure that equals MuJoCo's qpos layout
    q = v = 0
    for i, t in enumerate(types):
        if mj.qposadr[i] != q or mj.dofadr[i] != v:
            raise RuntimeError("unexpected MuJoCo qpos/qvel layout (joint addresses are not consecutive)")
        q += _JNT_DIMS[t][0]
        v += _JNT_DIMS[t][1]
    return mj


def reorder_to_model(clip: Clip, mj: ModelJoints) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Maps the clip's columns onto the model joint order. Returns qpos, qvel in model layout and an info dict."""
    names = clip.joint_names
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"{clip.name}: duplicated joint names {dup}")
    type_by_name = dict(zip(mj.names, mj.types))
    missing = [n for n in mj.names if n not in names]
    if missing:
        raise ValueError(f"{clip.name}: joints of the env model are missing in joint_names: {missing}. "
                         f"(LocoMuJoCo would silently fill them with zeros.) Model joint order: {mj.names}")
    unknown = [n for n in names if n not in type_by_name]

    q_cols, v_cols = {}, {}
    iq = iv = 0
    for n in names:
        dq, dv = _JNT_DIMS[type_by_name[n]] if n in type_by_name else (1, 1)   # unknown joints: assumed 1-DoF
        q_cols[n] = np.arange(iq, iq + dq)
        v_cols[n] = np.arange(iv, iv + dv)
        iq += dq
        iv += dv
    if clip.qpos.shape[1] != iq or clip.qvel.shape[1] != iv:
        raise ValueError(f"{clip.name}: joint_names {names} imply qpos width {iq} and qvel width {iv}, but the arrays "
                         f"are {clip.qpos.shape[1]} and {clip.qvel.shape[1]} wide")

    q_idx = np.concatenate([q_cols[n] for n in mj.names])
    v_idx = np.concatenate([v_cols[n] for n in mj.names])
    info = dict(reordered=(names[:len(mj.names)] != mj.names) or bool(unknown), dropped_unknown_joints=unknown)
    return clip.qpos[:, q_idx], clip.qvel[:, v_idx], info


# --------------------------------------------------------------------------------------------------------------------
# numerical helpers
# --------------------------------------------------------------------------------------------------------------------

def free_joint_quat_cols(mj: ModelJoints) -> List[np.ndarray]:
    return [np.arange(mj.qposadr[j] + 3, mj.qposadr[j] + 7) for j in mj.free_joint_ids]


def clean_quaternions(qpos: np.ndarray, quat_cols: Sequence[np.ndarray]) -> Dict:
    """Normalises each free-joint quaternion (w, x, y, z) and removes q / -q sign jumps (in place)."""
    stats = dict(max_norm_error=0.0, sign_flips_removed=0)
    for cols in quat_cols:
        q = qpos[:, cols]
        norm = np.linalg.norm(q, axis=1)
        if np.any(norm < 1e-6):
            raise ValueError("root quaternion with (near) zero norm found")
        stats["max_norm_error"] = max(stats["max_norm_error"], float(np.max(np.abs(norm - 1.0))))
        q = q / norm[:, None]
        dots = np.sum(q[1:] * q[:-1], axis=1)
        step_sign = np.where(dots < 0.0, -1.0, 1.0)
        sign = np.concatenate([[1.0], np.cumprod(step_sign)])
        if sign[0] * q[0, 0] < 0:      # start with w >= 0 (cosmetic, does not change the rotation)
            sign = -sign
        stats["sign_flips_removed"] += int(np.sum(step_sign < 0))
        qpos[:, cols] = q * sign[:, None]
    return stats


def resample(qpos: np.ndarray, qvel: np.ndarray, f_in: float, f_out: float,
             quat_cols: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Cubic-spline (positions, velocities) + SLERP (free-joint quaternions) on the exact grid t = k / f_out."""
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation, Slerp

    n_in = qpos.shape[0]
    if abs(f_in - f_out) < 1e-9:
        return qpos.copy(), qvel.copy()
    t_in = np.arange(n_in) / f_in
    n_out = int(np.floor((n_in - 1) * f_out / f_in + 1e-6)) + 1
    t_out = np.minimum(np.arange(n_out) / f_out, t_in[-1])

    quat_flat = np.concatenate(quat_cols) if len(quat_cols) else np.zeros(0, dtype=int)
    other = np.setdiff1d(np.arange(qpos.shape[1]), quat_flat)
    q_out = np.empty((n_out, qpos.shape[1]))
    q_out[:, other] = CubicSpline(t_in, qpos[:, other], axis=0)(t_out)
    for cols in quat_cols:
        rot = Rotation.from_quat(qpos[:, cols][:, [1, 2, 3, 0]])      # scipy uses (x, y, z, w)
        q_out[:, cols] = Slerp(t_in, rot)(t_out).as_quat()[:, [3, 0, 1, 2]]
    v_out = CubicSpline(t_in, qvel, axis=0)(t_out)
    return q_out, v_out


def finite_difference_qvel(model, qpos: np.ndarray, frequency: float) -> np.ndarray:
    """Central differences in MuJoCo's tangent space (one-sided at the ends): free joints give the linear velocity
    in the world frame and the angular velocity in the body frame, i.e. the MuJoCo qvel convention."""
    import mujoco
    n = qpos.shape[0]
    dt = 1.0 / frequency
    out = np.zeros((n, model.nv))
    tmp = np.zeros(model.nv)
    q = np.ascontiguousarray(qpos, dtype=np.float64)
    for t in range(n):
        a, b = max(t - 1, 0), min(t + 1, n - 1)
        mujoco.mj_differentiatePos(model, tmp, (b - a) * dt, q[a], q[b])
        out[t] = tmp
    return out


def _quat_to_mat(q_wxyz: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q_wxyz[:, [1, 2, 3, 0]]).as_matrix()


def qvel_consistency(model, mj: ModelJoints, qpos: np.ndarray, qvel: np.ndarray, frequency: float) -> Dict:
    """Compares qvel with finite differences of qpos (interior frames). Relative RMS errors per block, plus a test
    whether the free-joint velocities look like they are expressed in the wrong frame."""
    fd = finite_difference_qvel(model, qpos, frequency)
    if qpos.shape[0] < 3:
        return dict(note="too few frames")
    sl = slice(1, -1)

    def rel(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b ** 2)), 1e-9))

    def worst(a, b):
        e = np.abs(a - b).max(axis=1)
        return float(e.max()), int(np.argmax(e)) + 1          # +1: interior frames start at index 1

    out = {}
    joint_dofs = np.ones(mj.nv, dtype=bool)
    for j in mj.free_joint_ids:
        d = mj.dofadr[j]
        q = mj.qposadr[j]
        joint_dofs[d:d + 6] = False
        R = _quat_to_mat(qpos[sl, q + 3:q + 7])                       # body -> world
        lin, ang = qvel[sl, d:d + 3], qvel[sl, d + 3:d + 6]
        fd_lin_world, fd_ang_body = fd[sl, d:d + 3], fd[sl, d + 3:d + 6]
        fd_lin_body = np.einsum("tji,tj->ti", R, fd_lin_world)           # R^T v
        fd_ang_world = np.einsum("tij,tj->ti", R, fd_ang_body)           # R w
        name = mj.names[j]
        out[f"{name}_linear_rel_rms"] = rel(lin, fd_lin_world)
        out[f"{name}_linear_rel_rms_if_body_frame"] = rel(lin, fd_lin_body)
        out[f"{name}_angular_rel_rms"] = rel(ang, fd_ang_body)
        out[f"{name}_angular_rel_rms_if_world_frame"] = rel(ang, fd_ang_world)
        out[f"{name}_linear_max_abs_err"], out[f"{name}_linear_worst_frame"] = worst(lin, fd_lin_world)
        out[f"{name}_angular_max_abs_err"], out[f"{name}_angular_worst_frame"] = worst(ang, fd_ang_body)
    if joint_dofs.any():
        out["joints_rel_rms"] = rel(qvel[sl][:, joint_dofs], fd[sl][:, joint_dofs])
        out["joints_max_abs_err"], out["joints_worst_frame"] = worst(qvel[sl][:, joint_dofs], fd[sl][:, joint_dofs])
    return out


QVEL_REL_RMS_WARN = 0.25    # finite differences at 30-40 Hz match good qvel to a few percent
QVEL_ABS_ERR_WARN = 5.0     # rad/s or m/s: a jump of this size is almost always a wrap-around/convention bug


def joint_range_violations(mj: ModelJoints, qpos: np.ndarray, tol: float = 1e-6) -> List[Dict]:
    rows = []
    for j, (name, t) in enumerate(zip(mj.names, mj.types)):
        if t not in (_JNT_HINGE, _JNT_SLIDE) or not mj.limited[j]:
            continue
        lo, hi = mj.ranges[j]
        x = qpos[:, mj.qposadr[j]]
        bad = (x < lo - tol) | (x > hi + tol)
        if bad.any():
            rows.append(dict(joint=name, range=[float(lo), float(hi)], min=float(x.min()), max=float(x.max()),
                             frames_outside=int(bad.sum()), fraction_outside=float(bad.mean()),
                             max_excess_rad=float(max(lo - x.min(), x.max() - hi, 0.0))))
    return rows


def clip_to_joint_ranges(mj: ModelJoints, qpos: np.ndarray) -> None:
    for j, t in enumerate(mj.types):
        if t in (_JNT_HINGE, _JNT_SLIDE) and mj.limited[j]:
            a = mj.qposadr[j]
            qpos[:, a] = np.clip(qpos[:, a], mj.ranges[j, 0], mj.ranges[j, 1])


def root_rotation_spread(qpos: np.ndarray, quat_cols: np.ndarray) -> float:
    """Max angle (deg) between the root orientations and their mean -- RootPoseTrajTerminalStateHandler terminates an
    episode when the root rotation leaves this spread + 30 deg (computed on the whole dataset)."""
    from scipy.spatial.transform import Rotation
    q = qpos[:, quat_cols][:, [1, 2, 3, 0]]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    c = Rotation.from_quat(q).mean().as_quat()
    d = np.clip(q @ c, -1.0, 1.0)
    return float(np.degrees(np.max(2.0 * np.arccos(d))))     # same (sign-sensitive) formula as the handler


# --------------------------------------------------------------------------------------------------------------------
# LocoMuJoCo trajectory construction
# --------------------------------------------------------------------------------------------------------------------

def base_traj_info(model, mj: ModelJoints, frequency: float):
    import jax.numpy as jnp
    from loco_mujoco.trajectory import TrajectoryInfo, TrajectoryModel
    return TrajectoryInfo(list(mj.names), model=TrajectoryModel(int(model.njnt), jnp.array(model.jnt_type)),
                          frequency=float(frequency))


def extend_clip_kinematics(env, info, qpos: np.ndarray, qvel: np.ndarray):
    """Runs LocoMuJoCo's ExtendTrajData replay (same as extend_motion in loco_mujoco/smpl/retargeting.py) on ONE clip.
    One clip at a time on purpose: play_trajectory() resets to fixed_start_conf=(0, 0) after every episode, so a
    multi-clip replay would record clip 0 again instead of clip 1, 2, ..."""
    import jax.numpy as jnp
    from loco_mujoco.trajectory import Trajectory, TrajectoryData
    from loco_mujoco.datasets.data_generation import ExtendTrajData

    n = qpos.shape[0]
    data = TrajectoryData(qpos=jnp.asarray(qpos, dtype=jnp.float32), qvel=jnp.asarray(qvel, dtype=jnp.float32),
                          split_points=jnp.array([0, n]))
    env.load_trajectory(Trajectory(info=info, data=data), warn=False)
    if int(env.th.traj.data.qpos.shape[0]) != n:
        raise RuntimeError("TrajectoryHandler re-interpolated the clip; frequency does not match 1/env.dt")
    callback = ExtendTrajData(env, model=env._model, n_samples=n)
    env.play_trajectory(n_episodes=1, render=False, callback_class=callback, quiet=True)
    data_ext, info_ext = callback.extend_trajectory_data(env.th.traj.data, env.th.traj.info)
    return Trajectory(info=info_ext, data=data_ext)


def build_trajectory(clips: List[Clip], env_name: str = DEFAULT_ENV, env_kwargs: Optional[Dict] = None,
                     extend: bool = True, target_frequency: Optional[float] = None, recompute_qvel: bool = False,
                     joint_range: str = "warn", check_qvel: bool = True, verbose: bool = True):
    """Builds a LocoMuJoCo Trajectory from clips. Returns (trajectory, report_dict)."""
    import jax.numpy as jnp
    from loco_mujoco.trajectory import Trajectory, TrajectoryData

    t0 = time.time()
    env = make_env(env_name, env_kwargs)
    model = env._model
    mj = model_joints(model)
    control_freq = 1.0 / env.dt
    quat_cols = free_joint_quat_cols(mj)
    if verbose:
        log(f"env {env_name}: control dt = {env.dt:.6g} s ({control_freq:.6g} Hz), njnt = {model.njnt}, "
            f"nq = {mj.nq}, nv = {mj.nv}")
        log(f"model joint order: {mj.names}")

    if extend:
        if target_frequency is not None and abs(target_frequency - control_freq) > 1e-9:
            raise ValueError(f"with kinematics extension the output must be at the control frequency "
                             f"{control_freq} Hz (got --target-frequency {target_frequency})")
        out_freq = control_freq
    else:
        freqs = sorted({c.frequency for c in clips})
        if target_frequency is not None:
            out_freq = float(target_frequency)
        elif len(freqs) == 1:
            out_freq = freqs[0]
        else:
            raise ValueError(f"clips have different frequencies {freqs}; pass --target-frequency")

    report = dict(converter_version=__version__, env=env_name, env_kwargs=env_kwargs or {}, env_dt=float(env.dt),
                  output_frequency=out_freq, extended_kinematics=extend, model_joint_names=mj.names, clips=[])
    per_clip_q, per_clip_v, n_in_viol = [], [], 0
    for k, clip in enumerate(clips):
        qpos, qvel, ro = reorder_to_model(clip, mj)
        qstats = clean_quaternions(qpos, quat_cols)
        n_in_viol += sum(v["frames_outside"] for v in joint_range_violations(mj, qpos))
        crep = dict(name=clip.name, frames_in=int(qpos.shape[0]), frequency_in=clip.frequency,
                    input_joint_order_differs_from_model=ro["reordered"],
                    dropped_unknown_joints=ro["dropped_unknown_joints"],
                    root_quat_max_norm_error=qstats["max_norm_error"],
                    root_quat_sign_flips_removed=qstats["sign_flips_removed"])
        if check_qvel:   # on the input qvel (also when it is replaced below, so the report says why)
            crep["qvel_vs_finite_difference"] = qvel_consistency(model, mj, qpos, qvel, clip.frequency)
        qpos, qvel = resample(qpos, qvel, clip.frequency, out_freq, quat_cols)
        clean_quaternions(qpos, quat_cols)
        if recompute_qvel:
            qvel = finite_difference_qvel(model, qpos, out_freq)
        crep["frames_out"] = int(qpos.shape[0])
        per_clip_q.append(qpos)
        per_clip_v.append(qvel)
        report["clips"].append(crep)
        if verbose:
            msg = (f"clip {k}: {clip.name}: {crep['frames_in']} frames @ {clip.frequency:g} Hz -> "
                   f"{crep['frames_out']} frames @ {out_freq:g} Hz")
            if ro["reordered"]:
                msg += " | columns reordered to model order"
            if ro["dropped_unknown_joints"]:
                msg += f" | dropped unknown joints {ro['dropped_unknown_joints']}"
            if qstats["sign_flips_removed"]:
                msg += f" | {qstats['sign_flips_removed']} quaternion sign flip(s) removed"
            if qstats["max_norm_error"] > 1e-3:
                msg += f" | root quaternion re-normalised (max |norm-1| = {qstats['max_norm_error']:.3g})"
            log(msg)
            if "qvel_vs_finite_difference" in crep:
                c = crep["qvel_vs_finite_difference"]
                blocks = [key[:-len("_rel_rms")] for key in c if key.endswith("_rel_rms")]
                log("        qvel vs finite differences of qpos: " + ", ".join(
                    f"{b} rel.RMS {c[b + '_rel_rms']:.3f} / max {c[b + '_max_abs_err']:.2f} "
                    f"(frame {c[b + '_worst_frame']})" for b in blocks if b + "_max_abs_err" in c))
                bad = [b for b in blocks if b + "_max_abs_err" in c and
                       (c[b + "_rel_rms"] > QVEL_REL_RMS_WARN or c[b + "_max_abs_err"] > QVEL_ABS_ERR_WARN)]
                if bad and recompute_qvel:
                    log(f"        note: input qvel of {bad} does not match qpos; it is replaced (--recompute-qvel)")
                elif bad:
                    log(f"        WARNING: qvel of {bad} does not match the motion in qpos (frame numbers are input "
                        f"frames of this clip). These values go into the expert observations and the reset states. "
                        f"Check the qvel convention of the retargeter or use --recompute-qvel.")
                for j in mj.free_joint_ids:
                    n = mj.names[j]
                    if c[f"{n}_angular_rel_rms_if_world_frame"] < 0.5 * c[f"{n}_angular_rel_rms"]:
                        log(f"        WARNING: '{n}' angular velocity matches the WORLD frame better than the body "
                            f"frame; MuJoCo expects body-frame angular velocity for free joints")
                    if c[f"{n}_linear_rel_rms_if_body_frame"] < 0.5 * c[f"{n}_linear_rel_rms"]:
                        log(f"        WARNING: '{n}' linear velocity matches the BODY frame better than the world "
                            f"frame; MuJoCo expects world-frame linear velocity for free joints")

    # joint ranges (on the resampled data that will be stored)
    all_q = np.concatenate(per_clip_q, axis=0)
    viol = joint_range_violations(mj, all_q)
    report["joint_range_violations_before_clipping"] = viol
    report["joint_range_violating_input_frames"] = int(n_in_viol)
    if viol:
        lines = [f"{v['joint']}: {v['frames_outside']} frames ({100 * v['fraction_outside']:.1f}%), range "
                 f"[{v['range'][0]:.3f}, {v['range'][1]:.3f}], data [{v['min']:.3f}, {v['max']:.3f}], max excess "
                 f"{np.degrees(v['max_excess_rad']):.1f} deg" for v in viol]
        if joint_range == "error":
            raise ValueError("joint angles outside the MJCF ranges:\n  " + "\n  ".join(lines))
        if verbose:
            log(f"joint range check: {len(viol)} joint(s) outside the MJCF range"
                f"{' -> clipped' if joint_range == 'clip' else ' (kept as is; the fork does not check or clip)'}")
            for ln in lines:
                log("        " + ln)
            if n_in_viol == 0:
                log("        (the input frames are inside the ranges: the excess comes from spline overshoot "
                    "between samples; --joint-range clip removes it)")
        if joint_range == "clip":
            for q in per_clip_q:
                clip_to_joint_ranges(mj, q)
            if recompute_qvel:
                per_clip_v = [finite_difference_qvel(model, q, out_freq) for q in per_clip_q]
    elif verbose:
        log("joint range check: all hinge angles inside the MJCF ranges")

    # assemble
    info = base_traj_info(model, mj, out_freq)
    if extend:
        trajs = []
        for k, (q, v) in enumerate(zip(per_clip_q, per_clip_v)):
            trajs.append(extend_clip_kinematics(env, info, q, v))
        traj = Trajectory.concatenate(trajs) if len(trajs) > 1 else trajs[0]
        traj = Trajectory(info=traj.info, data=traj.data)
    else:
        lengths = [q.shape[0] for q in per_clip_q]
        split_points = np.concatenate([[0], np.cumsum(lengths)])
        data = TrajectoryData(qpos=jnp.asarray(np.concatenate(per_clip_q), dtype=jnp.float32),
                              qvel=jnp.asarray(np.concatenate(per_clip_v), dtype=jnp.float32),
                              split_points=jnp.asarray(split_points))
        traj = Trajectory(info=info, data=data)

    sp = np.asarray(traj.data.split_points)
    q_all = np.asarray(traj.data.qpos)
    root_q = free_joint_quat_cols(mj)
    report.update(n_clips=int(sp.size - 1), n_frames=int(sp[-1]), split_points=sp.tolist(),
                  is_complete=bool(traj.data.is_complete), seconds=float(time.time() - t0))
    if root_q:
        rq = mj.qposadr[mj.free_joint_ids[0]]
        report["root_height_min_max"] = [float(q_all[:, rq + 2].min()), float(q_all[:, rq + 2].max())]
        report["root_rotation_spread_deg"] = root_rotation_spread(q_all, root_q[0])
    if verbose:
        log(f"trajectory: {report['n_clips']} clip(s), {report['n_frames']} frames @ {out_freq:g} Hz, "
            f"split_points = {report['split_points'] if len(sp) <= 12 else str(sp[:6].tolist()) + ' ...'}, "
            f"complete kinematics = {report['is_complete']}")
        if "root_height_min_max" in report:
            lo, hi = report["root_height_min_max"]
            spread = report["root_rotation_spread_deg"]
            log(f"root height range {lo:.3f} .. {hi:.3f} m; root rotation spread {spread:.1f} deg "
                f"(RootPoseTrajTerminalStateHandler allows spread + 30 deg"
                f"{' -> rotation termination effectively off' if spread + 30 >= 180 else ''})")
    return traj, report


def save_and_verify(traj, out_path: str, verbose: bool = True) -> Dict:
    from loco_mujoco.trajectory import Trajectory
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    traj.save(out_path)
    loaded = Trajectory.load(out_path)
    ok = (loaded.info.joint_names == traj.info.joint_names
          and abs(float(loaded.info.frequency) - float(traj.info.frequency)) < 1e-9
          and np.array_equal(np.asarray(loaded.data.split_points), np.asarray(traj.data.split_points))
          and np.allclose(np.asarray(loaded.data.qpos), np.asarray(traj.data.qpos))
          and np.allclose(np.asarray(loaded.data.qvel), np.asarray(traj.data.qvel))
          and bool(loaded.data.is_complete) == bool(traj.data.is_complete))
    if not ok:
        raise RuntimeError(f"reloading {out_path} with Trajectory.load gave different data")
    size_mb = os.path.getsize(out_path) / 2 ** 20
    if verbose:
        log(f"saved {out_path} ({size_mb:.1f} MB); Trajectory.load round trip OK")
    return dict(output=os.path.abspath(out_path), size_mb=size_mb, reload_ok=ok)


# --------------------------------------------------------------------------------------------------------------------
# paths in the report
# --------------------------------------------------------------------------------------------------------------------

# folders that belong to the machine or its user (compared in lower case)
_MACHINE_FOLDER_NAMES = ("users", "home", "appdata", "temp", "tmp")
PRIVATE_NAME = "<dir>"      # written instead of a folder name that would show the user or the machine


def _within(path: str, folder: str) -> bool:
    """True when the absolute `path` is `folder` itself or lies below it (case-insensitive on Windows)."""
    path, folder = os.path.normcase(path), os.path.normcase(folder)
    try:
        return os.path.commonpath([path, folder]) == folder
    except ValueError:                                      # Windows: another drive
        return False


def _abspath(path: str) -> str:
    """os.path.abspath without a Windows long-path or device prefix, so that the checks compare like with like."""
    full = os.path.abspath(path)
    if os.sep == "\\" and full[:2] == "\\\\" and full[2:3] in ("?", ".") and full[3:4] == "\\":
        rest = full[4:]
        if rest[1:2] == ":":                                # \\?\C:\x -> C:\x
            full = rest
        elif rest[:4].upper() == "UNC\\":                   # \\?\UNC\server\share\x -> \\server\share\x
            full = "\\" + rest[3:]
    return full


def _user_names() -> List[str]:
    """The user name in lower case: the name of the home folder and the login name."""
    home = os.path.expanduser("~")
    names = {os.path.basename(os.path.normpath(home)).lower()} if os.path.isabs(home) else set()
    try:
        names.add(getpass.getuser().lower())
    except Exception:                                       # no login name available
        pass
    return [n for n in names if n]


def _machine_folder(parts: List[str], i: int) -> bool:
    """True when parts[i] (lower-case parts of an absolute path, i >= 0) is a home or temp folder or holds one: named
    'users', 'home', 'appdata', 'temp' or 'tmp', an account folder (C:/Users/<name>, /home/<name>, /mnt/c/Users/<name>
    on WSL), or macOS's temp folder /var/folders/<x>/<id>/T or a folder between it and /var/folders (also /private)."""
    if parts[i] in _MACHINE_FOLDER_NAMES or (i > 0 and parts[i - 1] in ("users", "home")):
        return True
    return any(parts[j - 1:j + 1] == ["var", "folders"] for j in range(max(i - 3, 1), i + 1))


def record_path(path: str, anchor_dir: str) -> str:
    """How a local path is written into the report (a file that gets shared): relative to `anchor_dir` with '/'
    separators when the file lies inside that folder, otherwise only its name. Only the name, too, when the relative
    path would show the machine's own folders: `anchor_dir` is a home or temp folder or lies above one (this account's
    home and temp folder, any C:/Users/<name> or /home/<name>, also /mnt/c/Users/<name> on WSL, a drive root, /tmp,
    macOS's /var/folders), or a folder on the way is named 'Users', 'home', 'AppData', 'Temp' or 'tmp' or its name
    contains the user name. File names are kept as given (the user chose them), unless the name is the user name
    itself; the last part counts as a folder when the path is an existing folder. A name that would show the user or
    the machine, or that was not typed (a drive or root, '.', '..'), is written as '<dir>'. Never an absolute path, a
    drive letter, '..' or a user name (other than inside a file name the user chose)."""
    full, anchor = _abspath(path), _abspath(anchor_dir)
    try:
        rel = os.path.relpath(full, anchor)
    except ValueError:                                      # Windows: another drive
        rel = os.pardir
    users = _user_names()
    parts = [x.lower() for x in os.path.splitdrive(full)[1].split(os.sep) if x]

    def private(i: int) -> bool:                            # folder parts[i] shows the user or the machine
        return _machine_folder(parts, i) or any(u in parts[i] for u in users)

    # the last part is a file name, kept as given, unless it is the user name or the path is an existing folder
    last_private = bool(parts) and (parts[-1] in users or (private(len(parts) - 1) and os.path.isdir(full)))
    first = len(parts) - len(rel.split(os.sep))             # index of the first part below the anchor
    machine = [_abspath(p) for p in (os.path.expanduser("~"), tempfile.gettempdir()) if os.path.isabs(p)]
    if (os.path.isabs(rel) or rel == os.curdir or rel.split(os.sep)[0] == os.pardir
            or any(_within(p, anchor) for p in machine)
            or (first > 0 and _machine_folder(parts, first - 1))        # the anchor itself is a home or temp folder
            or any(private(i) for i in range(first, len(parts) - 1)) or last_private):
        name = os.path.basename(os.path.normpath(path))     # the name as typed
        return PRIVATE_NAME if name in ("", os.curdir, os.pardir) or last_private else name
    return rel.replace(os.sep, "/")


def _is_local_path(s: str) -> bool:
    """True when an --env-kwargs string is a local path: absolute or rooted, starting with a drive letter or '~', with
    a '..' part, or the name of an existing file or folder. Other strings ('walk/neutral', '3/4', URLs) are kept."""
    return (os.path.isabs(s) or s[:1] in ("/", "\\") or (s[1:2] == ":" and s[:1].isascii() and s[:1].isalpha())
            or s[:1] == "~" or ".." in re.split(r"[\\/]", s) or (s != "" and os.path.exists(s)))


def report_for_file(report: Dict, report_path: str) -> Dict:
    """Copy of the report as it is written to `report_path`: output, inputs ('@frame-range' suffixes kept), the same
    options and every string in env_kwargs (dict keys too) that is a local path (see _is_local_path, e.g. 'spec') go
    through record_path relative to the report's folder."""
    anchor = os.path.dirname(os.path.abspath(report_path))

    def spec(s: str) -> str:
        path, _ = parse_input_spec(s)
        return record_path(path, anchor) + s[len(path):]

    def kwargs(v):
        if isinstance(v, dict):
            return {kwargs(k): kwargs(x) for k, x in v.items()}
        if isinstance(v, list):
            return [kwargs(x) for x in v]
        if isinstance(v, str) and _is_local_path(v):
            return record_path(os.path.expanduser(v), anchor)
        return v

    env_kwargs = kwargs(report["env_kwargs"])
    opts = dict(report["options"], inputs=[spec(s) for s in report["options"]["inputs"]],
                output=record_path(report["options"]["output"], anchor),
                report=record_path(report["options"]["report"], anchor))
    if env_kwargs != report["env_kwargs"]:
        opts["env_kwargs"] = json.dumps(env_kwargs)         # the JSON string as typed holds the same path
    return dict(report, env_kwargs=env_kwargs, output=record_path(report["output"], anchor),
                inputs=[spec(s) for s in report["inputs"]], options=opts)


# --------------------------------------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="input .npz file(s), optionally with frame ranges: file.npz@0:2000,3000:")
    p.add_argument("-o", "--output", required=True, help="output trajectory .npz (Trajectory.save format)")
    p.add_argument("--env", default=DEFAULT_ENV, help="LocoMuJoCo env that defines the model (default UnitreeH1; "
                                                       "MjxUnitreeH1 has the same joints/bodies/sites)")
    p.add_argument("--env-kwargs", default="{}", help="JSON dict passed to the env constructor, e.g. "
                                                      "'{\"timestep\": 0.002, \"n_substeps\": 5}'")
    p.add_argument("--no-extend", action="store_true", help="store qpos/qvel only (no body/site kinematics). Not "
                                                            "enough for MimicReward with sites or site metrics")
    p.add_argument("--target-frequency", type=float, default=None,
                   help="output frequency for --no-extend (default: the input frequency)")
    p.add_argument("--recompute-qvel", action="store_true",
                   help="replace qvel by central finite differences of qpos (mujoco.mj_differentiatePos)")
    p.add_argument("--joint-range", choices=["warn", "clip", "error"], default="warn",
                   help="what to do with hinge angles outside the MJCF joint ranges (default warn)")
    p.add_argument("--no-qvel-check", action="store_true", help="skip the qvel vs finite-difference report")
    p.add_argument("--report", default=None, help="optional path of a JSON file with the conversion report (file "
                                                  "paths in it are relative to its folder, or bare file names)")
    args = p.parse_args(argv)

    clips: List[Clip] = []
    for spec in args.inputs:
        clips.extend(load_clips(spec))
    log(f"{len(clips)} clip(s) from {len(args.inputs)} input(s)")

    traj, report = build_trajectory(clips, env_name=args.env, env_kwargs=json.loads(args.env_kwargs),
                                    extend=not args.no_extend, target_frequency=args.target_frequency,
                                    recompute_qvel=args.recompute_qvel, joint_range=args.joint_range,
                                    check_qvel=not args.no_qvel_check)
    report.update(save_and_verify(traj, args.output))
    report["inputs"] = list(args.inputs)
    report["options"] = vars(args)
    if args.report:
        with open(args.report, "w", encoding="utf-8", newline="\n") as f:      # LF line endings on every platform
            json.dump(report_for_file(report, args.report), f, indent=2)
        log(f"report written to {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
