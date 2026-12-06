r"""Check that a rollout file follows the rollout file contract. numpy only; runs in either Python environment.

Usage: python check_rollout_file.py FILE.npz [FILE2.npz ...] [--traj h1_neutral_march_100hz.npz]
Prints one line per check (ok / WARN / FAIL) and a per-condition summary. Exit code 1 if any check fails.
With --traj, frame 0 of every env is also compared with the reference frame given by start_clip / start_frame.

Checked: loads with allow_pickle=False; required fields, shapes and dtypes; allowed target_style values; unique
condition names; switch_step and alpha ranges; cond constant over time except one change at switch_step; alpha
conditions equal the mix of the alpha 0 and alpha 1 vectors; identical reset states across conditions (unless the
file has start_clip_k / start_frame_k); alive starts True, never comes back, and equals the fall rule
(absorbing OR pelvis tilt > 30 deg OR non-finite state); finite state and unit quaternion while alive; no jumps of
the root while alive. WARN when agent_path or traj_path is an absolute path, or when a string field (meta_json
parsed) holds what markers() finds, with patterns of this file (not the recorder's clean-up in rollout_io.py): a path
from a drive (C:\ C:/), a server (\\server\ //server/), a / or \ with two parts after it (/home/x, \data\x,
cfg:/data/x), a home folder (Users/NAME, home/NAME, also C:Users\NAME, /c/Users/NAME), '~/' or '~NAME/', '../', a
URL-encoded separator (%5C %2F), the separators also doubled or \u-escaped; a relative path with three parts or more
(a/b/c: what an older clean-up left of a longer path, but also a relative path given on purpose, runs/E4/x.npz, which
the WARN then says); this machine's home or temp folder (with or without the drive), its user name next to a
separator, as '~NAME' or as a whole (quoted) text, and 'AppData', as older recordings hold them: share only files
without one. Not found: a relative path of two parts without '..', a home folder or the user name (runs/x.npz), and
a folder name without its separators.
"""
import argparse
import getpass
import json
import os
import re
import sys
import tempfile

import numpy as np

REQUIRED = ('qpos', 'qvel', 'absorbing', 'alive', 'cond', 'cond_names', 'target_style', 'switch_step', 'alpha',
            'text', 'start_clip', 'start_frame', 'fps', 'method', 'seed', 'agent_path', 'traj_path')
TARGETS = ('neutral', 'stomp', 'unknown', 'neutral>stomp', 'stomp>neutral')
SWITCH_TARGETS = ('neutral>stomp', 'stomp>neutral')
TILT_LIMIT_DEG = 30.0
MAX_ROOT_STEP_M = 0.2           # per frame at 100 Hz (expert: about 0.01 m)


class Report:
    def __init__(self):
        self.fails, self.warns = 0, 0

    def ok(self, msg):
        print(f'  ok    {msg}')

    def warn(self, msg):
        self.warns += 1
        print(f'  WARN  {msg}')

    def fail(self, msg):
        self.fails += 1
        print(f'  FAIL  {msg}')

    def check(self, cond, msg, warn_only=False):
        if cond:
            self.ok(msg)
        elif warn_only:
            self.warn(msg)
        else:
            self.fail(msg)
        return bool(cond)


def _strings(x):
    """Every string (dict keys too) of a JSON value."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)
    elif isinstance(x, str):
        yield x


# ------------------------------------------------------------------------------------------------ local paths
# A detector of its own, written from what a path looks like, not from rollout_io.scrub_text (a form the clean-up
# misses is still found here). A separator is \ or /, also doubled, \u-escaped or URL-encoded.
_SEP = r'(?:\\|/|%5[cC]|%2[fF]|\\u005[cC]|\\u002[fF])'
PATH_FORMS = ('drive path', 'server path', 'absolute path', 'home folder', '~ path', 'parent folder path',
              'URL-encoded path', 'folder path')      # the general forms; the other labels are of this machine


def user_names():
    """This machine's user name and home folder name (3 characters or more)."""
    names = {os.path.basename(os.path.expanduser('~').rstrip('\\/'))}
    try:
        names.add(getpass.getuser())
    except Exception:                                     # noqa: BLE001  (no user name, e.g. in a container)
        pass
    return sorted(n for n in names if len(n) >= 3)


def _folder(p):
    """One of this machine's folders with any separators, with or without its drive, as written, JSON-escaped
    (\\u00eb) or with ascii() escapes (\\xeb)."""
    p = re.sub(r'^[A-Za-z]:', '', str(p)).strip('\\/')
    alts = {(_SEP + '+').join(re.escape(x) for x in re.split(r'[\\/]+', f) if x)
            for f in (p, json.dumps(p)[1:-1], ascii(p)[1:-1])}
    return re.compile('(?:' + '|'.join(sorted(a for a in alts if a)) + r')(?![\w.-])', re.I)


def markers(extra=()):
    """(label, pattern) of what a shared file must not hold: the PATH_FORMS (see the docstring at the top), this
    machine's home and temp folders, its user name, 'AppData', and the `extra` strings (e.g. a test marker)."""
    no = r'[^\s\\/\'"<>|]'                                # a character of a name (no space, separator or quote)
    out = [('drive path', re.compile(r'(?<![A-Za-z0-9])[A-Za-z](?::|%3[aA])' + _SEP)),
           ('server path', re.compile(r'(?<![\w:\\/])(?:\\{2,}|//)(?:[?.]|[\w$-][\w.$-]*)' + _SEP)),
           ('absolute path', re.compile(r'(?<![\w.\\/~-])[\\/]' + no + r'+[\\/]' + no)),
           ('home folder', re.compile(r'(?<![\w.-])(?:users|home)' + _SEP + '+' + no, re.I)),
           ('~ path', re.compile(r'(?<![\w.])~[\w.-]*' + _SEP)),
           ('parent folder path', re.compile(r'(?<![\w.~\\/-])\.\.' + _SEP)),
           ('URL-encoded path', re.compile(r'%(?:5[cC]|2[fF])')),
           ('folder path', re.compile(r'[^\s\\/\'"<>|:]+(?:' + _SEP + r'+[^\s\\/\'"<>|:]+){2,}')),   # a/b/c: layout
           ('this home folder', _folder(os.path.expanduser('~'))), ('this temp folder', _folder(tempfile.gettempdir())),
           ('AppData', re.compile('appdata', re.I))]
    for u in user_names():
        n = '~?' + re.escape(u)
        out.append(('user name', re.compile(_SEP + n + r'(?![\w.-])|(?<![\w.-])' + n + _SEP + r'|(?<![\w.~-])~'
                                            + re.escape(u) + r'(?![\w.-])|\A' + n + r'\Z|([\'"])' + n + r'\1', re.I)))
    return out + [('marker', re.compile(re.escape(x), re.I)) for x in extra if x]


def privacy_hits(s, marks=None):
    """Labels of the markers (default markers()) found in a string; empty = none."""
    s = str(s)
    return {lab for lab, rx in (markers() if marks is None else marks) if rx.search(s)}


def tilt_deg(qpos):
    q = qpos[..., 3:7].astype(np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    return np.degrees(np.arccos(np.clip(1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2), -1, 1)))


def check_file(path, traj=None):
    R = Report()
    print(f'== {path}')
    try:
        z = np.load(path, allow_pickle=False)
        f = {k: z[k] for k in z.files}
    except Exception as e:                                    # noqa: BLE001
        R.fail(f'cannot load with allow_pickle=False: {type(e).__name__}: {e}')
        return R
    R.ok(f'loads with allow_pickle=False ({len(f)} fields)')
    missing = [k for k in REQUIRED if k not in f]
    if not R.check(not missing, 'required fields present' + (f'; missing {missing}' if missing else '')):
        return R
    obj = [k for k, v in f.items() if v.dtype == object]
    R.check(not obj, 'no object arrays' + (f': {obj}' if obj else ''))

    qpos, qvel = f['qpos'], f['qvel']
    if not R.check(qpos.ndim == 4 and qpos.shape[-1] == 26, f'qpos is (K,T,E,26): {qpos.shape}'):
        return R
    K, T, E, _ = qpos.shape
    d = f['cond'].shape[-1] if f['cond'].ndim == 3 else -1
    shapes = dict(qpos=((K, T, E, 26), np.float32), qvel=((K, T, E, 25), np.float32),
                  absorbing=((K, T, E), np.bool_), alive=((K, T, E), np.bool_), cond=((K, T, d), np.float32))
    for k, (shp, dt) in shapes.items():
        R.check(f[k].shape == shp and f[k].dtype == dt, f'{k} {dt.__name__} {shp}: got {f[k].dtype} {f[k].shape}')
    for k in ('cond_names', 'target_style', 'text'):
        R.check(f[k].shape == (K,) and f[k].dtype.kind == 'U', f'{k} str (K,): got {f[k].dtype} {f[k].shape}')
    R.check(f['switch_step'].shape == (K,) and f['switch_step'].dtype.kind in 'iu', 'switch_step int (K,)')
    R.check(f['alpha'].shape == (K,) and f['alpha'].dtype.kind == 'f', 'alpha float (K,)')
    for k in ('start_clip', 'start_frame'):
        R.check(f[k].shape == (E,) and f[k].dtype.kind in 'iu', f'{k} int (E,): got {f[k].dtype} {f[k].shape}')
    R.check(f['fps'].ndim == 0 and f['fps'].dtype.kind == 'f', 'fps float scalar')
    R.check(f['seed'].ndim == 0 and f['seed'].dtype.kind in 'iu', 'seed int scalar')
    for k in ('method', 'agent_path', 'traj_path'):
        R.check(f[k].ndim == 0 and f[k].dtype.kind == 'U', f'{k} str scalar')
    opt = dict(env_done=((K, T, E), 'b'), actions=((K, T, E, 19), 'f'), start_clip_k=((K, E), 'iu'),
               start_frame_k=((K, E), 'iu'), cond_group=((K,), 'U'), interp_group=((K,), 'U'))
    for k, (shp, kinds) in opt.items():
        if k in f:
            R.check(f[k].shape == shp and f[k].dtype.kind in kinds, f'optional {k} {shp}: got {f[k].dtype} {f[k].shape}')
    if 'train_seed' in f:
        R.check(f['train_seed'].ndim == 0 and f['train_seed'].dtype.kind in 'iu', 'optional train_seed int scalar')
    else:
        R.warn('train_seed missing: evaluate.py uses the rollout seed as the training seed')
    if 'q_logits' in f:
        R.check(f['q_logits'].ndim == 4 and f['q_logits'].shape[:3] == (K, T, E) and f['q_logits'].dtype == np.float32,
                f"optional q_logits float32 (K,T,E,n): {f['q_logits'].shape}")
    for k in ('agent_sha1', 'traj_sha1'):
        if k in f:
            R.check(f[k].ndim == 0 and f[k].dtype.kind == 'U' and re.fullmatch(r'([0-9a-f]{40})?', str(f[k])),
                    f'optional {k}: 40 hex digits or empty')
    meta = None
    if 'meta_json' in f:
        try:
            meta = json.loads(str(f['meta_json']))
            R.ok('meta_json parses')
        except ValueError as e:
            R.fail(f'meta_json does not parse: {e}')
    # every string field (meta_json parsed): local paths and this machine's names (markers(), not the recorder's
    # clean-up)
    local = {k: {'absolute path'} for k in ('agent_path', 'traj_path') if re.match(r'[A-Za-z]:[\\/]|[\\/]', str(f[k]))}
    marks = markers()
    for k, v in f.items():
        if v.dtype.kind not in 'US':
            continue
        texts = list(_strings(meta)) if k == 'meta_json' and meta is not None else \
            [s.decode('utf-8', 'replace') if isinstance(s, bytes) else str(s) for s in np.atleast_1d(v).ravel().tolist()]
        for s in texts:
            found = privacy_hits(s, marks)
            if found:
                local.setdefault(k, set()).update(found)
    chosen = local and all(v == {'folder path'} for v in local.values())    # maybe a relative path given on purpose
    R.check(not local, 'no local paths in the file (file names only)' +
            (f'; found {dict((k, sorted(v)) for k, v in sorted(local.items()))}: ' +
             ('share the file only if these relative paths hold folders you chose (runs/E4/x.npz), else after '
              're-recording it' if chosen else 'share the file only after re-recording it') if local else ''),
            warn_only=True)
    if R.fails:
        return R

    fps = float(f['fps'])
    R.check(abs(fps - 100.0) < 1e-9, f'fps = {fps:g} (100 expected for H1)', warn_only=True)
    names = [str(x) for x in f['cond_names']]
    tgt = [str(x) for x in f['target_style']]
    sw = f['switch_step'].astype(int)
    al = f['alpha'].astype(float)
    R.check(len(set(names)) == K, 'cond_names unique')
    bad = [t for t in tgt if t not in TARGETS]
    R.check(not bad, f'target_style values in {TARGETS}' + (f'; bad: {bad}' if bad else ''))
    R.check(np.all((sw == -1) | ((sw >= 1) & (sw <= T - 1))), 'switch_step is -1 or in 1..T-1')
    R.check(all((t in SWITCH_TARGETS) <= (s >= 0) for t, s in zip(tgt, sw)),
            'every switch target_style has a switch_step')
    R.check(all(s < 0 or t in SWITCH_TARGETS + ('unknown',) for t, s in zip(tgt, sw)),
            'conditions with a switch_step have a switch target_style (or unknown)')
    R.check(np.all(np.isnan(al) | ((al >= 0) & (al <= 1))), 'alpha is NaN or in [0, 1]')
    R.check(np.all(np.isnan(al) | (sw < 0)), 'no condition is both an alpha and a switch condition')

    # condition vectors over time
    cond = f['cond']
    if d > 0:
        okc = True
        for k in range(K):
            c = cond[k]
            if sw[k] < 0:
                okc &= bool(np.all(c == c[:1]))
            else:
                s = sw[k]
                okc &= bool(np.all(c[:s] == c[:1]) and np.all(c[s:] == c[s:s + 1]) and np.any(c[0] != c[s]))
        R.check(okc, 'cond is constant over time, except one change exactly at switch_step')
        grp = [str(x) for x in f['interp_group']] if 'interp_group' in f else ['all'] * K
        okm = True
        for g in set(grp):
            idx = [k for k in range(K) if grp[k] == g and not np.isnan(al[k])]
            a0 = [k for k in idx if al[k] == 0.0]
            a1 = [k for k in idx if al[k] == 1.0]
            if len(idx) > 2 and len(a0) == 1 and len(a1) == 1:
                v0, v1 = cond[a0[0], 0], cond[a1[0], 0]
                for k in idx:
                    okm &= bool(np.allclose(cond[k, 0], (1 - al[k]) * v0 + al[k] * v1, atol=1e-6))
        if np.any(~np.isnan(al)):
            R.check(okm, 'alpha conditions are (1 - alpha) * cond(alpha=0) + alpha * cond(alpha=1)')
    else:
        R.check(np.all(sw < 0) and np.all(np.isnan(al)), 'd = 0: no switch or alpha conditions')

    # starts
    per_cond_starts = 'start_clip_k' in f or 'start_frame_k' in f
    if per_cond_starts:
        R.ok('start_clip_k / start_frame_k present: starts may differ by condition (identical-start check skipped)')
        sc, sf = f.get('start_clip_k'), f.get('start_frame_k')
        if sc is not None:
            R.check(np.all(sc >= 0), 'start_clip_k >= 0')
    else:
        R.check(np.all(f['start_clip'] >= 0) and np.all(f['start_frame'] >= 0), 'start_clip, start_frame >= 0')
        same = all(np.array_equal(qpos[k, 0], qpos[0, 0]) and np.array_equal(qvel[k, 0], qvel[0, 0]) for k in range(K))
        R.check(same, 'frame 0 (reset state) identical for every condition')
    R.check(np.abs(qpos[:, 0, :, :2]).max() < 1e-6, 'root x/y is 0 at frame 0', warn_only=True)
    if traj is not None and not per_cond_starts:
        tz = np.load(traj, allow_pickle=False)
        tq, sp = np.asarray(tz['qpos']), np.asarray(tz['split_points']).astype(int)
        ok_idx = np.all(f['start_clip'] < len(sp) - 1)
        if R.check(ok_idx, 'start_clip within the trajectory'):
            idx = sp[f['start_clip']] + f['start_frame']
            ok_idx = np.all(idx < sp[f['start_clip'] + 1])
            if R.check(ok_idx, 'start_frame within its clip'):
                err = np.abs(tq[idx][:, 2:] - qpos[0, 0][:, 2:]).max()
                R.check(err < 1e-4, f'frame 0 equals the reference frame (start_clip, start_frame), max |diff| {err:.1e}')

    # alive / falls
    alive, absorbing = f['alive'], f['absorbing']
    R.check(alive[:, 0].all(), 'alive at frame 0 for every episode', warn_only=True)
    R.check(not np.any(alive[:, 1:] & ~alive[:, :-1]), 'alive never comes back after a fall (monotone)')
    with np.errstate(invalid='ignore'):
        tilt = tilt_deg(qpos)
        nonfinite = ~np.isfinite(qpos).all(-1) | ~np.isfinite(qvel).all(-1)
        fall = absorbing | (tilt > TILT_LIMIT_DEG) | nonfinite
    expected = ~np.logical_or.accumulate(fall, axis=1)
    mism = int((expected != alive).sum())
    R.check(mism == 0, f'alive equals the fall rule (absorbing | tilt > {TILT_LIMIT_DEG:g} deg | non-finite)'
            + (f'; {mism} frames differ' if mism else ''))
    if alive.any():
        R.check(np.isfinite(qpos[alive]).all() and np.isfinite(qvel[alive]).all(), 'qpos, qvel finite while alive')
        qn = np.linalg.norm(qpos[alive][:, 3:7].astype(np.float64), axis=-1)
        R.check(np.abs(qn - 1).max() < 1e-3, f'root quaternion has unit norm while alive (max dev {np.abs(qn - 1).max():.1e})')
        both = alive[:, 1:] & alive[:, :-1]
        if both.any():
            step = np.linalg.norm(np.diff(qpos[..., :3].astype(np.float64), axis=1), axis=-1)[both]
            R.check(step.max() < MAX_ROOT_STEP_M, f'no root jumps while alive (max {step.max():.3f} m per frame)',
                    warn_only=True)
    if 'env_done' in f:
        R.ok(f"env_done present (information only): {int(f['env_done'].sum())} frames set")

    # summary
    t_fall = alive.sum(1)                    # (K, E): frames alive
    print(f'  K={K} T={T} ({T / fps:g} s) E={E} d={d}  method={str(f["method"])!r} seed={int(f["seed"])}'
          + (f' train_seed={int(f["train_seed"])}' if 'train_seed' in f else ''))
    for k in range(K):
        extra = (f' alpha={al[k]:g}' if not np.isnan(al[k]) else '') + (f' switch@{sw[k]}' if sw[k] >= 0 else '')
        print(f'    [{k}] {names[k]!r} target={tgt[k]}{extra}: fell {int((t_fall[k] < T).sum())}/{E}, '
              f'median alive {np.median(t_fall[k]) / fps:.2f} s')
    print(f'  result: {"FAIL" if R.fails else "PASS"} ({R.fails} failed, {R.warns} warnings)')
    return R


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('files', nargs='+')
    ap.add_argument('--traj', default=None, help='reference trajectory (checks frame 0 against start_clip/frame)')
    a = ap.parse_args(argv)
    fails = sum(check_file(p, a.traj).fails > 0 for p in a.files)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
