"""Render episodes of rollout files (the contract format in ../README.md) as labelled side-by-side videos or as a
filmstrip PNG.

One panel = one episode of one condition of one rollout file, seen from the side by a camera that follows the pelvis
(smoothed position and heading). Each panel has a label: method / condition / outcome (fall time and, when
gait_metrics.py can be imported, the episode's median stomp_score in the analysis window). Every panel shows the
same time window, so the clip length is fixed whatever happens; after a fall the panel shows `--fall-tail` seconds
more, then freezes (dimmed).

Layout: one row when there are at most 4 panels, otherwise one row per (episode, file) and one column per
condition; `--cols` overrides. Conditions are chosen per file with `--cond` or with a suffix `FILE@cond[,cond]`
(name, index, target style, `alpha=0.3`, or the exact text). Episodes are matched across files by their start
(start_clip, start_frame), so two methods are compared from the same initial state (`--match index` turns it off).

Episode choice (`--pick`), always printed so that a figure can say how its episode was chosen:
  first    episodes 0..n-1 (default; or the indices given with --episode)
  random   n random episodes (--seed); use this for user-study clips
  typical  episode(s) whose median stomp is closest to the median over episodes, in every panel
  gain     needs 2 files A B: episode with the largest  sum_conds |stomp_A - y| - |stomp_B - y|,  y = 0 for
           neutral and 1 for stomp (largest improvement of B over A)
  typical and gain skip episodes without a stomp score in every panel (too short before a fall, or no stride);
  --survivors keeps only episodes in which no panel falls before the end of the shown window.

Usage (any venv with mujoco, numpy, imageio(+imageio-ffmpeg), pillow; pandas for the stomp labels):
  python render_rollout.py FILE --list [--stomp]                       conditions, falls, per-episode stomp
  python render_rollout.py FILE --cond neutral stomp --episode 3 --out ep3.mp4 [--gif]
  python render_rollout.py A.npz B.npz --cond stomp --pick gain --out gain.mp4
  python render_rollout.py gail.npz@0 ours.npz@stomp --pick typical --out typical.mp4
  python render_rollout.py FILE --cond neutral stomp --filmstrip 6 --start 4 --seconds 1.2 --out strip.png
  python render_rollout.py A.npz B.npz --cond neutral stomp --pick random --n 4 --survivors \
         --clips-dir study_clips --no-labels                            one unlabelled clip per panel + key.csv
  key.csv has one row per clip: file (as given when that is a relative path without '..', a home folder, AppData or
  the user name, else its file name; when two files would get the same value, '#' and the first 12 hex digits of
  each one's sha1 are added), method, condition, target, episode, start, fall, clip_stomp (median stomp of the
  strides inside the shown interval and the analysis window; clip_strides of them) and the episode's median.
The H1 model is found from --xml, $H1_XML or the installed loco_mujoco_models package. Headless Linux: MUJOCO_GL=egl.
"""
import argparse
import csv
import getpass
import hashlib
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = {'neutral': 0.0, 'stomp': 1.0}
STYLE_CLIPS = {'h1_neutral_march_100hz.npz': {0: 'Neutral', 1: 'March'}}   # start-clip names for our trajectory
CONTRACT_KEYS = ('qpos', 'qvel', 'absorbing', 'alive', 'cond', 'cond_names', 'target_style', 'switch_step', 'alpha',
                 'text', 'start_clip', 'start_frame', 'fps', 'method', 'seed', 'agent_path', 'traj_path')


# ================================================================================================ loading
def pelvis_tilt_deg(q):
    """Angle between the pelvis z axis and the world vertical (q[..., 3:7] = wxyz)."""
    x, y = q[..., 4], q[..., 5]
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def first_false(a, axis):
    """Index of the first False along `axis`, or the axis length if there is none."""
    a = np.asarray(a, bool)
    return np.where((~a).any(axis), np.argmin(a, axis=axis), a.shape[axis])


class Rollout:
    """Contract fields as numpy arrays. Files written by the prototype recorder (metrics_proto/rollout/
    rollout_eval.py: meta_json, t_fall, qpos_init ...) are adapted: alive = before the first absorbing step or
    pelvis tilt > 30 deg (with --autoreset files also before the first done, after which the env teleported)."""

    def __init__(self, path):
        self.path, self.name = path, os.path.basename(path)
        z = np.load(path, allow_pickle=False)
        self.keys = set(z.files)
        self.problems = []
        if 'alive' in self.keys:
            self._contract(z)
        elif 'meta_json' in self.keys and 't_fall' in self.keys:
            self._prototype(z)
        else:
            raise ValueError(f'{path}: neither a contract rollout (no "alive") nor a prototype file (no meta_json)')
        self.K, self.T, self.E = self.qpos.shape[:3]
        self.fall = first_false(self.alive, axis=1)                   # (K, E): first non-alive step, T if none
        if not hasattr(self, 'last_frame'):                           # last frame of the same episode (no reset)
            self.last_frame = np.full((self.K, self.E), self.T - 1)
        clip_names = STYLE_CLIPS.get(os.path.basename(self.traj_path.replace('\\', '/')), {})
        self.clip_name = lambda c: clip_names.get(int(c), f'clip {int(c)}')

    def _contract(self, z):
        g = lambda k, d=None: z[k] if k in self.keys else d
        self.fmt = 'contract'
        self.problems = check_contract(z)
        self.qpos = z['qpos']
        K, T, E = self.qpos.shape[:3]
        self.alive = z['alive'].astype(bool)
        self.fps = float(g('fps', 100.0))
        self.cond_names = [str(s) for s in np.atleast_1d(g('cond_names', np.array([f'cond{k}' for k in range(K)])))]
        self.target_style = [str(s) for s in np.atleast_1d(g('target_style', np.array(['unknown'] * K)))]
        self.switch_step = np.atleast_1d(g('switch_step', np.full(K, -1))).astype(int)
        self.alpha = np.atleast_1d(g('alpha', np.full(K, np.nan))).astype(float)
        self.text = [str(s) for s in np.atleast_1d(g('text', np.array([''] * K)))]
        if 'start_clip_k' in self.keys:                               # starts differ by condition (expert windows)
            self.start_clip = z['start_clip_k'].astype(int)
            self.start_frame = z['start_frame_k'].astype(int)
        else:
            self.start_clip = np.tile(np.atleast_1d(g('start_clip', np.full(E, -1))).astype(int)[None], (K, 1))
            self.start_frame = np.tile(np.atleast_1d(g('start_frame', np.full(E, -1))).astype(int)[None], (K, 1))
        self.method = str(g('method', 'unknown'))
        self.seed = int(g('seed', -1))
        self.train_seed = int(g('train_seed', self.seed))
        self.traj_path = str(g('traj_path', ''))

    def _prototype(self, z):
        meta = json.loads(str(z['meta_json']))
        self.fmt = 'prototype' + (' (auto-reset)' if meta.get('autoreset') else '')
        self.qpos = z['qpos']
        K, T, E = self.qpos.shape[:3]
        fall = z['absorbing'].astype(bool) | (pelvis_tilt_deg(self.qpos) > 30.0)
        if meta.get('autoreset'):                     # the qpos of a done step is already the next episode's start
            done = z['done'].astype(bool)
            fall |= done
            self.last_frame = first_false(~done, axis=1) - 1
        self.alive = np.arange(T)[None, :, None] < first_false(~fall, axis=1)[:, None, :]
        self.fps = 1.0 / float(meta.get('dt', 0.01))
        self.cond_names = [str(s) for s in meta.get('labels', [f'cond{k}' for k in range(K)])]
        self.target_style = ['unknown'] * K
        self.switch_step, self.alpha, self.text = np.full(K, -1), np.full(K, np.nan), [''] * K
        self.start_clip = z['traj_no_init'].astype(int)
        self.start_frame = z['subtraj_step_no_init'].astype(int)
        self.method, self.seed = str(meta.get('algo', 'unknown')), int(meta.get('seed', -1))
        self.train_seed = self.seed
        self.traj_path = str(meta.get('traj', ''))


def check_contract(z):
    """Deviations from the contract (missing keys, shapes, dtypes, alive not monotone). Empty list = fine."""
    out = [f'missing key {k}' for k in CONTRACT_KEYS if k not in z.files]
    if 'qpos' not in z.files or 'alive' not in z.files:
        return out
    q, a = z['qpos'], z['alive']
    if q.ndim != 4 or q.shape[-1] != 26:
        return out + [f'qpos shape {q.shape}, expected (K,T,E,26)']
    K, T, E = q.shape[:3]
    shapes = dict(qvel=(K, T, E, 25), absorbing=(K, T, E), alive=(K, T, E), cond_names=(K,), target_style=(K,),
                  switch_step=(K,), alpha=(K,), text=(K,), start_clip=(E,), start_frame=(E,), fps=(), method=(),
                  seed=(), agent_path=(), traj_path=(), q_logits=(K, T, E, None), actions=(K, T, E, 19),
                  env_done=(K, T, E), start_clip_k=(K, E), start_frame_k=(K, E))
    for k, s in shapes.items():
        if k in z.files and (z[k].ndim != len(s) or any(b is not None and a_ != b for a_, b in zip(z[k].shape, s))):
            out.append(f'{k} shape {z[k].shape}, expected {s}')
    if 'cond' in z.files and (z['cond'].ndim != 3 or z['cond'].shape[:2] != (K, T)):
        out.append(f'cond shape {z["cond"].shape}, expected (K,T,d)')
    for k, dt in (('qpos', np.float32), ('qvel', np.float32), ('cond', np.float32), ('absorbing', np.bool_),
                  ('alive', np.bool_)):
        if k in z.files and z[k].dtype != dt:
            out.append(f'{k} dtype {z[k].dtype}, expected {np.dtype(dt).name}')
    if a.dtype == np.bool_ and (np.diff(a.astype(np.int8), axis=1) > 0).any():
        out.append('alive becomes True again after a False (must stay False after the first fall)')
    if 'target_style' in z.files:
        bad = sorted({str(s) for s in z['target_style']} -
                     {'neutral', 'stomp', 'unknown', 'neutral>stomp', 'stomp>neutral'})
        if bad:
            out.append(f'target_style values {bad} not in neutral|stomp|unknown|neutral>stomp|stomp>neutral')
    if 'start_clip_k' in z.files and 'start_frame_k' not in z.files:
        out.append('start_clip_k without start_frame_k')
    return out


# ================================================================================================ stomp (optional)
class StompScorer:
    """Median stomp_score of an episode in the protocol's analysis window, using gait_metrics.py (same folder,
    --gait-dir or $H1_GAIT_DIR). Only for labels and episode choice; the reported numbers come from evaluate.py."""

    def __init__(self, gait_dir=None, skip_s=2.0, pre_fall_s=0.5, min_window_s=2.0):
        self.skip_s, self.pre_fall_s, self.min_window_s = skip_s, pre_fall_s, min_window_s
        self.G, self.error, self.cache = None, None, {}
        for d in (gait_dir, os.environ.get('H1_GAIT_DIR'), HERE):
            if d and os.path.isfile(os.path.join(d, 'gait_metrics.py')):
                sys.path.insert(0, d)
                try:
                    import gait_metrics
                    self.G = gait_metrics.GaitAnalyzer()
                    self.source = os.path.join(d, 'gait_metrics.py')
                except Exception as ex:                                  # noqa: BLE001 (report and go on)
                    self.error = f'gait_metrics import failed ({type(ex).__name__}: {ex})'
                break
        else:
            self.error = 'gait_metrics.py not found (use --gait-dir)'

    def window(self, r, k, e, t0=None, t1=None):
        """[a, b) frames: drop the first skip_s and the pre_fall_s before a fall; optional extra limits t0/t1 (s)."""
        f = int(r.fall[k, e])
        a = int(round(self.skip_s * r.fps))
        b = f - int(round(self.pre_fall_s * r.fps)) if f < r.T else r.T
        if t0 is not None:
            a = max(a, int(round(t0 * r.fps)))
        if t1 is not None:
            b = min(b, int(round(t1 * r.fps)))
        return a, b

    def __call__(self, r, k, e, t0=None, t1=None):
        """(median stomp, number of strides) of the strides inside the window; NaN when it has no stride.
        As in evaluate.py, strides are found on all frames before the fall and kept when they start and end inside
        the window, so the label equals median_stomp of episodes.csv."""
        key = (r.path, k, e, t0, t1)
        if key not in self.cache:
            a, b = self.window(r, k, e, t0, t1)
            s = (np.nan, 0)
            f = int(r.fall[k, e])
            if self.G is not None and b > a and f >= 10:
                ek = (r.path, k, e)
                if ek not in self.cache:
                    self.cache[ek] = self.G.analyze(np.asarray(r.qpos[k, :f, e], float), r.fps).strides
                D = self.cache[ek]
                D = D[(D['start_frame'] >= a) & (D['end_frame'] < b)]
                if len(D):
                    s = (float(np.median(D['stomp_score'])), int(len(D)))
            self.cache[key] = s
        return self.cache[key]


# ================================================================================================ panels
def parse_file_arg(arg):
    """'path.npz@stomp,neutral' -> ('path.npz', ['stomp', 'neutral']); a plain path -> (path, None)."""
    if '@' in arg:
        p, c = arg.rsplit('@', 1)
        if c and '/' not in c and '\\' not in c:
            return p, [s for s in c.split(',') if s]
    return arg, None


def key_names(rolls, specs):
    """key.csv's file per rollout: the path as given when it is relative and names no parent folder ('..'), home
    folder, AppData or user name, else the file name (no local path); '#' + 12 hex digits of the sha1 when two files
    would get the same value."""
    users = {os.path.basename(os.path.expanduser('~').rstrip('\\/')).lower(), 'users', 'home', 'appdata'}
    try:
        users.add(getpass.getuser().lower())
    except Exception:                                     # noqa: BLE001  (no user name, e.g. in a container)
        pass
    out = {}
    for r, (p, _) in zip(rolls, specs):
        parts = [x for x in re.split(r'[\\/]+', p) if x not in ('', '.')]
        rel = parts and not re.match(r'[\\/~]|[A-Za-z]:', p) and not ({'..', *users} & {x.lower() for x in parts[:-1]})
        out.setdefault(r, '/'.join(parts) if rel else r.name)
    vals = list(out.values())
    for r, v in out.items():
        if vals.count(v) > 1:                               # two files, one name: add their sha1
            with open(r.path, 'rb') as f:
                out[r] = f'{v}#{hashlib.sha1(f.read()).hexdigest()[:12]}'
    return out


def resolve_cond(r, tok):
    if re.fullmatch(r'-?\d+', tok):
        k = int(tok)
        if not -r.K <= k < r.K:
            raise SystemExit(f'{r.name}: condition index {k} out of range (K={r.K})')
        return k % r.K
    if tok in r.cond_names:
        return r.cond_names.index(tok)
    if tok.startswith('alpha='):
        hit = np.flatnonzero(np.isclose(r.alpha, float(tok[6:])))
        if len(hit) == 1:
            return int(hit[0])
    for field in (r.target_style, r.text):
        hit = [k for k, s in enumerate(field) if s == tok]
        if len(hit) == 1:
            return hit[0]
        if len(hit) > 1:
            raise SystemExit(f'{r.name}: "{tok}" matches conditions {[r.cond_names[k] for k in hit]}; '
                             'use a condition name or index')
    raise SystemExit(f'{r.name}: no condition "{tok}"; names {r.cond_names}, targets {r.target_style}')


def raw_target(r, k, overrides):
    """target_style as in the file (or --target), e.g. 'neutral>stomp' for a switch condition."""
    return overrides.get(r.cond_names[k], r.target_style[k])


def target_of(r, k, overrides):
    """Style the panel is judged against: the final style for a switch condition."""
    t = raw_target(r, k, overrides)
    return t.split('>')[-1] if '>' in t else t


def match_episode(r0, k0, e, r, k, mode):
    if mode == 'index' or r is r0:
        if e >= r.E:
            raise SystemExit(f'{r.name}: episode {e} out of range (E={r.E})')
        return e
    key = (r0.start_clip[k0, e], r0.start_frame[k0, e])
    hit = np.flatnonzero((r.start_clip[k] == key[0]) & (r.start_frame[k] == key[1]))
    if len(hit) == 0:
        raise SystemExit(f'{r.name}: no episode starts at clip {key[0]} frame {key[1]} (episode {e} of '
                         f'{r0.name}); the files do not share starts -- use --match index')
    return int(hit[0])


class Panel:
    def __init__(self, r, k, e, method, fall_tail_s):
        self.r, self.k, self.e, self.method = r, k, e, method
        q = np.asarray(r.qpos[k, :, e], float)
        f = int(r.fall[k, e])
        self.fell = f < r.T
        end = min(r.T - 1, f + int(round(fall_tail_s * r.fps))) if self.fell else r.T - 1
        end = max(0, min(end, int(r.last_frame[k, e])))
        bad = ~np.isfinite(q).all(axis=1)                              # stop before NaN or a teleport (reset)
        bad[1:] |= np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1) > 0.2
        if bad[:end + 1].any():
            end = max(0, int(np.argmax(bad[:end + 1])) - 1)
        self.end, self.fall_step = end, f
        self.q = q
        xy = gauss_smooth(q[:end + 1, :2], 0.25 * r.fps)
        w, x, y, zq = q[:end + 1, 3:7].T
        yaw = np.unwrap(np.arctan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq)))
        if self.fell and f <= end:
            yaw[f:] = yaw[f]                                           # a lying robot has no heading
        self.xy, self.yaw_deg = xy, np.degrees(gauss_smooth(yaw, 0.5 * r.fps))
        self.stomp = self.stomp_pre = self.stomp_post = None
        self.clip_id = self.cond_label = None

    def frame(self, t):
        """(data index, frozen) for episode time t (s)."""
        i = int(round(t * self.r.fps))
        return min(max(i, 0), self.end), i > self.end

    def lines(self, show_episode=True):
        r, k, e = self.r, self.k, self.e
        l1 = self.method
        if show_episode:
            l1 += f'  ·  ep {e}  ·  start {r.clip_name(r.start_clip[k, e])}'
            if r.start_frame[k, e] >= 0:
                l1 += f' f{r.start_frame[k, e]}'
        if r.text[k]:
            l2 = f'"{r.text[k]}"'
        elif np.isfinite(r.alpha[k]):
            l2 = f'{r.cond_names[k]}  (alpha = {r.alpha[k]:.2f})'
        else:
            l2 = r.cond_names[k]
            if r.target_style[k] not in ('unknown', r.cond_names[k]):
                l2 += f'  ({r.target_style[k]})'
        if r.switch_step[k] >= 0:
            l2 += f'  ·  switch at {r.switch_step[k] / r.fps:.1f} s'
        if self.cond_label is not None:
            l2 = self.cond_label
        dur = r.T / r.fps
        l3 = f'fell at {self.fall_step / r.fps:.2f} s' if self.fell else f'no fall in {dur:.0f} s'
        if self.stomp_pre is not None:
            l3 += f'  ·  stomp {fmt(self.stomp_pre)} → {fmt(self.stomp_post)}'
        elif self.stomp is not None:
            l3 += f'  ·  stomp {fmt(self.stomp)}'
        return [l1, l2, l3]


def fmt(v):
    return 'n/a' if v is None or not np.isfinite(v) else f'{v:.2f}'


def gauss_smooth(x, sigma):
    """Zero-phase Gaussian smoothing along axis 0 (reflect padding), sigma in frames."""
    x = np.asarray(x, float)
    if sigma < 0.3 or len(x) < 3:
        return x.copy()
    r = min(int(np.ceil(3 * sigma)), len(x) - 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    flat = x.reshape(len(x), -1)
    xp = np.pad(flat, [(r, r), (0, 0)], mode='reflect')
    return np.stack([np.convolve(xp[:, i], k, mode='valid') for i in range(flat.shape[1])], 1).reshape(x.shape)


# ================================================================================================ episode choice
def choose_episodes(rolls, sel, args, scorer, overrides):
    """sel: [(roll, [k...])]. Returns (list of episode indices of the first file, description)."""
    r0, k0 = sel[0][0], sel[0][1][0]
    t_end = args.start + args.seconds
    if args.episode:
        for e in args.episode:
            for r, ks in sel:
                for k in ks:
                    match_episode(r0, k0, e, r, k, args.match)          # raises if out of range / no match
        return args.episode, 'given indices'

    def matched(e):
        try:
            return [(r, k, match_episode(r0, k0, e, r, k, args.match)) for r, ks in sel for k in ks]
        except SystemExit:
            if args.pick == 'first':
                raise
            return None

    cand = []
    for e in range(r0.E):
        m = matched(e)
        if m is None:
            continue
        if args.survivors and any(r.fall[k, ee] < min(r.T, t_end * r.fps) for r, k, ee in m):
            continue
        cand.append((e, m))
    if len(cand) < r0.E:
        print(f'{len(cand)} of {r0.E} episodes are candidates ('
              + ('episode index' if args.match == 'index' else 'start') + ' found in every file'
              + (', no fall before the end of the window)' if args.survivors else ')'))
    if not cand:
        raise SystemExit('no episode is left after matching starts / --survivors')
    n = min(args.n, len(cand))
    if args.pick == 'first':
        return [e for e, _ in cand[:n]], 'first' + (' surviving' if args.survivors else '')
    if args.pick == 'random':
        rng = np.random.default_rng(args.seed)
        idx = sorted(rng.choice(len(cand), n, replace=False))
        return [cand[i][0] for i in idx], f'random (seed {args.seed}) among {len(cand)} candidates'
    if scorer.G is None:
        raise SystemExit(f'--pick {args.pick} needs stomp scores: {scorer.error}')
    S = np.array([[scorer(r, k, ee)[0] for r, k, ee in m] for _, m in cand])       # (n_cand, n_panels)
    if args.pick == 'typical':
        med = np.nanmedian(S, axis=0)
        d = np.abs(S - med).sum(axis=1)
        order = [i for i in np.argsort(d) if np.isfinite(d[i])]
        if not order:
            raise SystemExit('no episode has a stomp score in every panel')
        print('typical: median stomp per panel', np.round(med, 3).tolist())
        for i in order[:n]:
            print(f'  episode {cand[i][0]}: stomp {np.round(S[i], 3).tolist()}  sum |s - median| {d[i]:.3f}')
        return [cand[i][0] for i in order[:n]], 'typical (stomp closest to the per-panel median)'
    if args.pick == 'gain':
        if len(sel) != 2:
            raise SystemExit('--pick gain needs exactly two files: baseline A and method B')
        (ra, ka), (rb, kb) = sel
        if len(ka) not in (1, len(kb)):
            raise SystemExit('--pick gain: give A one condition or as many as B')
        pairs = [(ka[0] if len(ka) == 1 else ka[j], kb[j]) for j in range(len(kb))]
        G = np.zeros(len(cand))
        for j, (ia, ib) in enumerate(pairs):
            y = target_of(rb, ib, overrides)
            if y not in TARGET:
                y = target_of(ra, ia, overrides)
            if y not in TARGET:
                raise SystemExit(f'--pick gain: the target style of "{rb.cond_names[ib]}" is unknown; '
                                 f'pass --target {rb.cond_names[ib]}=neutral|stomp')
            col_a = [i for i, (r, k, _) in enumerate(cand[0][1]) if r is ra and k == ia][0]
            col_b = [i for i, (r, k, _) in enumerate(cand[0][1]) if r is rb and k == ib][0]
            G += np.abs(S[:, col_a] - TARGET[y]) - np.abs(S[:, col_b] - TARGET[y])
        order = [i for i in np.argsort(-G) if np.isfinite(G[i])]
        if not order:
            raise SystemExit('no episode has a stomp score in both files')
        print('gain = sum over conditions of |stomp_A - target| - |stomp_B - target| (A = first file):')
        for i in order[:max(n, 5)]:
            print(f'  episode {cand[i][0]}: gain {G[i]:+.3f}  stomp {np.round(S[i], 3).tolist()}')
        return [cand[i][0] for i in order[:n]], 'largest gain of B over A in |stomp - target|'
    raise SystemExit(f'unknown --pick {args.pick}')


# ================================================================================================ drawing
def find_xml(xml):
    cands = [xml, os.environ.get('H1_XML')]
    try:
        import loco_mujoco_models
        cands.append(os.path.join(os.path.dirname(loco_mujoco_models.__file__), 'unitree_h1', 'h1.xml'))
    except ImportError:
        pass
    for p in cands:
        if p and os.path.isfile(p):
            return p
    raise SystemExit('H1 model not found: pass --xml <.../unitree_h1/h1.xml> or set H1_XML')


class Scene:
    """Offscreen MuJoCo renderer of the LocoMuJoCo H1 scene: white sky, light grey checker floor (0.5 m squares),
    collision geoms hidden, limbs on the far side of the camera drawn lighter than the near ones, tracking camera."""

    def __init__(self, xml, width, height, distance=3.2, elevation=-12.0, view_offset=90.0, look_z=0.85):
        import mujoco
        self.mj = mujoco
        spec = mujoco.MjSpec.from_file(xml)
        for t in spec.textures:
            if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                t.rgb1, t.rgb2 = [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]
            elif t.builtin == mujoco.mjtBuiltin.mjBUILTIN_CHECKER:
                t.rgb1, t.rgb2 = [0.46, 0.46, 0.46], [0.42, 0.42, 0.42]
        spec.visual.rgba.haze = [1.0, 1.0, 1.0, 1.0]
        try:
            spec.geom('floor').rgba = [1.0, 1.0, 1.0, 1.0]                # neutral grey instead of green tint
        except Exception:                                                # noqa: BLE001 (other scene files)
            pass
        self.m = spec.compile()
        self.m.vis.global_.offwidth = max(int(self.m.vis.global_.offwidth), width)
        self.m.vis.global_.offheight = max(int(self.m.vis.global_.offheight), height)
        near = 'right_' if math.sin(math.radians(view_offset)) >= 0 else 'left_'   # camera side of the robot
        for g in range(self.m.ngeom):
            if self.m.geom_group[g] == 0 and self.m.geom_bodyid[g] > 0:
                b = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, int(self.m.geom_bodyid[g])) or ''
                c = 0.09 if b.startswith(near) else 0.34 if b.startswith(('left_', 'right_')) else 0.17
                self.m.geom_rgba[g] = [c, c, c * 1.05, 1.0]
        self.d = mujoco.MjData(self.m)
        self.ren = mujoco.Renderer(self.m, height, width)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[1] = 0                                      # collision geoms
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.elevation = distance, elevation
        self.view_offset, self.look_z = view_offset, look_z

    def render(self, q, xy, yaw_deg):
        self.d.qpos[:] = q
        self.mj.mj_forward(self.m, self.d)
        self.cam.lookat[:] = [xy[0], xy[1], self.look_z]
        self.cam.azimuth = yaw_deg + self.view_offset
        self.ren.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        return self.ren.render().copy()


_FONTS = {}


def font(size, bold=False):
    from PIL import ImageFont
    key = (size, bold)
    if key not in _FONTS:
        name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
        paths = []
        try:
            import matplotlib
            paths.append(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf', name))
        except ImportError:
            pass
        for p in paths + [name, 'arialbd.ttf' if bold else 'arial.ttf']:
            try:
                _FONTS[key] = ImageFont.truetype(p, size)
                break
            except OSError:
                continue
        else:
            _FONTS[key] = ImageFont.load_default()
    return _FONTS[key]


def fit_text(draw, text, f, width):
    if draw.textlength(text, font=f) <= width:
        return text
    while text and draw.textlength(text + '…', font=f) > width:
        text = text[:-1]
    return text + '…'


def wrap_text(draw, text, f, width):
    out, cur = [], ''
    for w in text.split(' '):
        nxt = (cur + ' ' + w).strip()
        if cur and draw.textlength(nxt, font=f) > width:
            out.append(cur)
            cur = w
        else:
            cur = nxt
    return out + ([cur] if cur else [])


def header(width, height, lines, fell, scale=1.0):
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (width, height), 'white')
    dr = ImageDraw.Draw(img)
    sizes = [int(17 * scale), int(15 * scale), int(15 * scale)]
    colors = [(0, 0, 0), (40, 40, 40), (160, 20, 20) if fell else (20, 90, 30)]
    y = int(4 * scale)
    for i, text in enumerate(lines):
        f = font(sizes[min(i, 2)], bold=(i == 0))
        dr.text((int(8 * scale), y), fit_text(dr, text, f, width - int(14 * scale)), fill=colors[min(i, 2)], font=f)
        y += sizes[min(i, 2)] + int(5 * scale)
    return np.asarray(img)


def overlay(img, t, frozen_msg=None, show_time=True):
    from PIL import Image, ImageDraw
    if frozen_msg:
        img = (0.55 * img + 0.45 * 255).astype(np.uint8)
    if not show_time and not frozen_msg:
        return img
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    f = font(max(12, img.shape[0] // 26))
    if show_time:
        dr.text((8, img.shape[0] - f.size - 8), f't = {t:.1f} s', fill=(30, 30, 30), font=f)
    if frozen_msg:
        w = dr.textlength(frozen_msg, font=f)
        dr.text(((img.shape[1] - w) / 2, 10), frozen_msg, fill=(160, 20, 20), font=f)
    return np.asarray(im)


def grid(tiles, cols, pad_to=16):
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    h, w = tiles[0].shape[:2]
    canvas = np.full((len(rows) * h, cols * w, 3), 255, np.uint8)
    for i, row in enumerate(rows):
        for j, t in enumerate(row):
            canvas[i * h:(i + 1) * h, j * w:(j + 1) * w] = t
    H, W = canvas.shape[:2]
    Hp, Wp = -(-H // pad_to) * pad_to, -(-W // pad_to) * pad_to
    if (Hp, Wp) != (H, W):
        c2 = np.full((Hp, Wp, 3), 255, np.uint8)
        c2[:H, :W] = canvas
        canvas = c2
    return canvas


def panel_image(scene, p, t, hdr, show_time):
    i, frozen = p.frame(t)
    img = scene.render(p.q[i], p.xy[i], p.yaw_deg[i])
    msg = None
    if frozen:
        msg = f'fell at {p.fall_step / p.r.fps:.2f} s' if p.fell else 'end of rollout'
    img = overlay(img, t, msg, show_time)
    return img if hdr is None else np.concatenate([hdr, img], axis=0)


def write_video(scene, panels, headers, cols, args, out):
    import imageio
    n_out = int(round(args.seconds * args.out_fps / args.speed))
    times = args.start + np.arange(n_out) * args.speed / args.out_fps
    os.makedirs(os.path.dirname(os.path.abspath(out)) or '.', exist_ok=True)
    wr = imageio.get_writer(out, fps=args.out_fps, codec='libx264', quality=7, macro_block_size=16,
                            ffmpeg_log_level='error')
    gif_frames, gif_every = [], max(1, int(round(args.out_fps / args.gif_fps)))
    for n, t in enumerate(times):
        frame = grid([panel_image(scene, p, t, h, not args.no_time) for p, h in zip(panels, headers)], cols)
        wr.append_data(frame)
        if args.gif and n % gif_every == 0:
            gif_frames.append(frame[::2, ::2])
    wr.close()
    print(f'wrote {out}  ({n_out} frames, {frame.shape[1]}x{frame.shape[0]}, {args.out_fps} fps, '
          f't = {times[0]:.2f}..{times[-1] + args.speed / args.out_fps:.2f} s)')
    if args.gif:
        gif = os.path.splitext(out)[0] + '.gif'
        imageio.mimsave(gif, gif_frames, duration=1000.0 * gif_every / args.out_fps, loop=0)
        print(f'wrote {gif}  ({len(gif_frames)} frames)')


def write_filmstrip(scene, panels, args, out):
    from PIL import Image, ImageDraw
    n = args.filmstrip
    times = (np.array(args.times, float) if args.times else
             args.start + (np.arange(n) * args.seconds / (n - 1) if n > 1 else np.zeros(1)))
    W, H = args.width, args.height
    cw = int(round(W * args.crop)) // 2 * 2
    c0 = (W - cw) // 2
    gap, lab_w, top = 6, 230, 30
    rows = []
    for p in panels:
        tiles = []
        for t in times:
            i, frozen = p.frame(t)
            img = scene.render(p.q[i], p.xy[i], p.yaw_deg[i])[:, c0:c0 + cw]
            if frozen:
                img = (0.55 * img + 0.45 * 255).astype(np.uint8)
            tiles.append(img)
        lab = Image.new('RGB', (lab_w, H), 'white')
        dr = ImageDraw.Draw(lab)
        y = 8
        for j, line in enumerate(p.lines(show_episode=False) if not args.no_labels else []):
            f = font(17 if j == 0 else 14, bold=(j == 0))
            for sub in wrap_text(dr, line, f, lab_w - 14):
                dr.text((6, y), sub, fill=(0, 0, 0) if j < 2 else ((160, 20, 20) if p.fell else (20, 90, 30)),
                        font=f)
                y += f.size + 4
            y += 4
        row = [np.asarray(lab)]
        for tile in tiles:
            row += [tile, np.full((H, gap, 3), 255, np.uint8)]
        rows.append(np.concatenate(row[:-1], axis=1))
    width = rows[0].shape[1]
    head = Image.new('RGB', (width, top), 'white')
    dr = ImageDraw.Draw(head)
    f = font(15)
    for j, t in enumerate(times):
        x = lab_w + j * (cw + gap) + cw / 2 - dr.textlength(f'{t:.2f} s', font=f) / 2
        dr.text((x, 6), f'{t:.2f} s', fill=(0, 0, 0), font=f)
    parts = [np.asarray(head)]
    for row in rows:
        parts += [row, np.full((gap, width, 3), 255, np.uint8)]
    img = np.concatenate(parts[:-1], axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(out)) or '.', exist_ok=True)
    Image.fromarray(img).save(out)
    print(f'wrote {out}  ({len(panels)} rows x {len(times)} frames at t = {np.round(times, 2).tolist()} s, '
          f'{img.shape[1]}x{img.shape[0]} px)')


# ================================================================================================ listing
def list_file(r, scorer, overrides, max_rows):
    print(f'== {r.path}\n   format {r.fmt}; method {r.method}; training seed {r.train_seed}; rollout seed {r.seed}; '
          f'fps {r.fps:g}; K={r.K} T={r.T} '
          f'({r.T / r.fps:.1f} s) E={r.E}; traj {os.path.basename(r.traj_path) or "?"}')
    for pr in r.problems:
        print(f'   contract: {pr}')
    for k in range(r.K):
        f = r.fall[k] < r.T
        t_alive = r.fall[k] / r.fps
        print(f'   [{k}] {r.cond_names[k]!r:24} target {raw_target(r, k, overrides):13} alpha {fmt(r.alpha[k]):5} '
              f'switch {r.switch_step[k]:5d}  falls {f.sum()}/{r.E}  median alive {np.median(t_alive):.1f} s'
              + (f'  text "{r.text[k]}"' if r.text[k] else ''))
    if scorer is None:
        return
    if scorer.G is None:
        print(f'   stomp: {scorer.error}')
        return
    sw = [r.switch_step[k] / r.fps if r.switch_step[k] >= 0 else None for k in range(r.K)]
    S = np.array([[scorer(r, k, e, t0=sw[k])[0] for k in range(r.K)] for e in range(r.E)])   # after a switch
    P = np.array([[scorer(r, k, e, t1=sw[k])[0] if sw[k] is not None else np.nan for k in range(r.K)]
                  for e in range(r.E)])                                                     # before a switch
    nanmed = lambda x: np.nanmedian(x) if np.isfinite(x).any() else np.nan
    print('   median stomp over episodes (analysis window; switch conditions: before -> after the switch): ' +
          ', '.join(f'{r.cond_names[k]} ' + (f'{fmt(nanmed(P[:, k]))} -> ' if sw[k] is not None else '')
                    + fmt(nanmed(S[:, k])) for k in range(r.K)))
    print('   ep  start          ' + ' '.join(f'{c[:14]:>16}' for c in r.cond_names)
          + '   (F = fell; time = first fall or end; stomp after the switch for switch conditions)')
    for e in range(min(r.E, max_rows)):
        cells = [f'{"F" if r.fall[k, e] < r.T else " "}{r.fall[k, e] / r.fps:5.1f}s {fmt(S[e, k]):>6}'
                 for k in range(r.K)]
        same = (r.start_clip[:, e] == r.start_clip[0, e]).all() and (r.start_frame[:, e] == r.start_frame[0, e]).all()
        start = (f'{r.clip_name(r.start_clip[0, e])[:8]:>8} {r.start_frame[0, e]:6d}' if same
                 else f'{"per cond":>15}')
        print(f'   {e:3d} {start} ' + ' '.join(f'{c:>16}' for c in cells))
    if r.E > max_rows:
        print(f'   ... {r.E - max_rows} more (--max-rows)')


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='+', help='rollout .npz files, optionally FILE@cond[,cond]')
    ap.add_argument('--out', help='.mp4 (video) or .png (with --filmstrip)')
    ap.add_argument('--list', action='store_true', help='print what is in the files and exit')
    ap.add_argument('--stomp', action='store_true', help='with --list: per-episode median stomp')
    ap.add_argument('--max-rows', type=int, default=40)
    ap.add_argument('--cond', nargs='+', help='conditions for files without @ (default: all)')
    ap.add_argument('--episode', type=int, nargs='+', help='episode indices in the first file')
    ap.add_argument('--pick', default='first', choices=['first', 'random', 'typical', 'gain'])
    ap.add_argument('--n', type=int, default=1, help='number of episodes to pick')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--survivors', action='store_true', help='only episodes without a fall in the shown window')
    ap.add_argument('--match', default='start', choices=['start', 'index'], help='episode matching across files')
    ap.add_argument('--target', nargs='+', default=[], metavar='COND=STYLE',
                    help='target style for conditions whose target_style is unknown, e.g. code1=stomp')
    ap.add_argument('--names', nargs='+', help='method name per file (default: the file\'s method)')
    ap.add_argument('--labels', nargs='+', help='replace the condition line of each panel (in panel order)')
    ap.add_argument('--no-labels', action='store_true')
    ap.add_argument('--no-time', action='store_true')
    ap.add_argument('--start', type=float, default=2.0, help='window start (s since reset)')
    ap.add_argument('--seconds', type=float, default=6.0, help='window length (s)')
    ap.add_argument('--fall-tail', type=float, default=1.0, help='seconds shown after a fall before freezing')
    ap.add_argument('--speed', type=float, default=1.0, help='playback speed (0.5 = slow motion)')
    ap.add_argument('--out-fps', type=int, default=30)
    ap.add_argument('--gif', action='store_true', help='also write a half-size gif next to the mp4')
    ap.add_argument('--gif-fps', type=float, default=15)
    ap.add_argument('--cols', type=int, help='panels per row')
    ap.add_argument('--width', type=int, default=480)
    ap.add_argument('--height', type=int, default=400)
    ap.add_argument('--distance', type=float, default=3.2)
    ap.add_argument('--elevation', type=float, default=-12.0)
    ap.add_argument('--view', type=float, default=90.0, help='camera azimuth relative to the heading (deg): 90 = '
                    'side view, robot walking to the right; 150 = front three-quarter; 180 = front; 30 = rear '
                    'three-quarter; -90 = other side')
    ap.add_argument('--filmstrip', type=int, metavar='N', help='write a PNG with N frames per panel')
    ap.add_argument('--times', type=float, nargs='+', help='filmstrip frame times (s), instead of N evenly spaced')
    ap.add_argument('--crop', type=float, default=0.5, help='filmstrip: kept fraction of the frame width')
    ap.add_argument('--clips-dir', help='write one clip per panel (shuffled ids) and key.csv into this folder')
    ap.add_argument('--xml', help='LocoMuJoCo H1 model (unitree_h1/h1.xml)')
    ap.add_argument('--gait-dir', help='folder with gait_metrics.py (default: next to this script)')
    args = ap.parse_args(argv)
    overrides = dict(t.split('=', 1) for t in args.target)

    specs = [parse_file_arg(a) for a in args.files]
    rolls, cache = [], {}
    for p, _ in specs:
        cache.setdefault(os.path.abspath(p), Rollout(p))
        rolls.append(cache[os.path.abspath(p)])
    use_stomp = not args.list or args.stomp
    scorer = StompScorer(args.gait_dir) if use_stomp else None
    if args.list:
        for r in dict.fromkeys(rolls):
            list_file(r, scorer, overrides, args.max_rows)
        return 0
    if not args.out and not args.clips_dir:
        raise SystemExit('give --out (or --clips-dir, or --list)')

    sel = []
    for r, (p, conds) in zip(rolls, specs):
        toks = conds or args.cond or [str(k) for k in range(r.K)]
        sel.append((r, [resolve_cond(r, t) for t in toks]))
    names = list(args.names or [])
    for i, r in enumerate(rolls[len(names):], start=len(names)):
        base = r.method if r.method not in ('', 'unknown') else os.path.splitext(r.name)[0]
        dup = sum(1 for q in rolls if q.method == r.method) > 1 and len(set(rolls)) > 1
        names.append(f'{base} (training seed {r.train_seed})' if dup and r.train_seed >= 0 else base)

    eps, how = choose_episodes(rolls, sel, args, scorer, overrides)
    print(f'episodes (of {rolls[0].name}): {eps}  [{how}]')
    panels = []
    for e in eps:
        for (r, ks), name in zip(sel, names):
            for k in ks:
                ee = match_episode(sel[0][0], sel[0][1][0], e, r, k, args.match)
                p = Panel(r, k, ee, name, args.fall_tail)
                if scorer is not None and scorer.G is not None:
                    if r.switch_step[k] >= 0:
                        sw = r.switch_step[k] / r.fps
                        p.stomp_pre, p.stomp_post = scorer(r, k, ee, t1=sw)[0], scorer(r, k, ee, t0=sw)[0]
                    else:
                        p.stomp = scorer(r, k, ee)[0]
                panels.append(p)
    if scorer is not None and scorer.G is None:
        print(f'note: no stomp in the labels ({scorer.error})')
    for p in panels:
        start = f'{p.r.clip_name(p.r.start_clip[p.k, p.e])} frame {p.r.start_frame[p.k, p.e]}'
        st = f'{fmt(p.stomp_pre)} -> {fmt(p.stomp_post)}' if p.stomp_pre is not None else fmt(p.stomp)
        print(f'  panel: {p.method} | {p.r.cond_names[p.k]} | episode {p.e} (start {start}) | '
              f'{"fell at %.2f s" % (p.fall_step / p.r.fps) if p.fell else "no fall"} | stomp {st}')
    if args.labels:
        if len(args.labels) != len(panels):
            raise SystemExit(f'--labels needs {len(panels)} entries (one per panel)')
        for p, lab in zip(panels, args.labels):
            p.cond_label = lab
    t_need = args.start + args.seconds
    short = [p for p in panels if p.r.T / p.r.fps < t_need - 1e-9]
    if short:
        print(f'warning: {len(short)} panel(s) end before {t_need:.1f} s; their last frame is held')

    scene = Scene(find_xml(args.xml), args.width, args.height, args.distance, args.elevation, args.view)
    if args.filmstrip:
        write_filmstrip(scene, panels, args, args.out)
        return 0

    def make_header(p, j):
        if args.no_labels:
            return header(args.width, 32, [f'clip {p.clip_id:02d}'], False) if p.clip_id is not None else None
        return header(args.width, 64, p.lines(), p.fell)

    if args.clips_dir:
        os.makedirs(args.clips_dir, exist_ok=True)
        ids = np.random.default_rng(args.seed).permutation(len(panels)) + 1
        rows, given = [], key_names(rolls, specs)
        for j, (p, cid) in enumerate(zip(panels, ids)):
            p.clip_id = int(cid)
            out = os.path.join(args.clips_dir, f'clip_{p.clip_id:02d}.mp4')
            write_video(scene, [p], [make_header(p, j)], 1, args, out)
            r = p.r
            cs, cn = (scorer(r, p.k, p.e, t0=args.start, t1=args.start + args.seconds)
                      if scorer is not None and scorer.G is not None else (np.nan, 0))
            rows.append(dict(clip_id=p.clip_id, file=given[r], method=p.method, cond_name=r.cond_names[p.k],
                             target_style=raw_target(r, p.k, overrides), text=r.text[p.k], alpha=r.alpha[p.k],
                             episode=p.e, start_clip=r.start_clip[p.k, p.e], start_frame=r.start_frame[p.k, p.e],
                             fell=p.fell, fall_s=p.fall_step / r.fps if p.fell else '',
                             clip_stomp=cs, clip_strides=cn, median_stomp=p.stomp,
                             stomp_before_switch=p.stomp_pre, stomp_after_switch=p.stomp_post,
                             t_start_s=args.start, seconds=args.seconds))
        key = os.path.join(args.clips_dir, 'key.csv')
        with open(key, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(sorted(rows, key=lambda x: x['clip_id']))
        print(f'wrote {len(rows)} clips and {key} (keep the key away from the raters)')
        return 0

    n_conds = max(len(ks) for _, ks in sel)
    cols = args.cols or (len(panels) if len(panels) <= 4 else n_conds)
    write_video(scene, panels, [make_header(p, j) for j, p in enumerate(panels)], cols, args, args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
