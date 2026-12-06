"""Read, check and write rollout files (the ROLLOUT FILE CONTRACT, see README.md). numpy only.

Every file is an npz that loads with allow_pickle=False:
  qpos float32 (K,T,E,26), qvel float32 (K,T,E,25), absorbing bool (K,T,E), alive bool (K,T,E),
  cond float32 (K,T,d), cond_names str (K,), target_style str (K,), switch_step int (K,), alpha float (K,),
  text str (K,), start_clip int (E,), start_frame int (E,), fps, method, seed, agent_path, traj_path;
  optional q_logits (K,T,E,n), actions (K,T,E,19), env_done bool (K,T,E),
  start_clip_k / start_frame_k int (K,E) (when the starts differ by condition, e.g. expert windows),
  interp_group str (K,) (to separate several interpolation sweeps in one file),
  train_seed int (the policy's training seed; 'seed' is the rollout seed that sets the start states).
  Statistics over seeds group by train_seed; a file without it uses seed instead (with a warning).
  meta_json str (rollout_eval.py details): a policy whose goal_type is not NoGoal gets a warning, and the code map
  used at recording time is reported.
  agent_path, traj_path are file names; optional agent_sha1, traj_sha1 str = sha1 of the agent pkl / trajectory bytes
  ('' = unknown). Older files lack the sha1 fields and may hold absolute paths; readers accept both.

No local paths in written files: the scripts write file names and sha1 hashes, never a path of the machine (it shows
the user name and folder layout). The helpers for that are at the end of this file (file_name, sha1_file, scrub_text,
scrub_argv, scrub_tree), with known_sha1 and same_agent, the rule that matches a code map to an agent.
check_rollout_file.py looks for local paths in a written file with its own patterns, not with these.
"""
import functools
import getpass
import hashlib
import json
import os
import re
import tempfile
import urllib.parse

import numpy as np

STYLES = ('neutral', 'stomp')
SWITCH_TARGETS = ('neutral>stomp', 'stomp>neutral')
TARGETS = STYLES + ('unknown',) + SWITCH_TARGETS


def _str_list(a):
    return [str(x) for x in np.atleast_1d(np.asarray(a)).tolist()]


def _scalar(z, key, default, cast):
    if key not in z.files:
        return default
    v = np.asarray(z[key])
    return cast(v.reshape(-1)[0]) if v.size else default


def load_rollout(path):
    """Return a dict with the contract fields (numpy arrays / python scalars), plus 'warnings' (list of str).
    Raises ValueError on problems that make the file unusable."""
    z = np.load(path, allow_pickle=False)
    warn, err = [], []
    if 'qpos' not in z.files:
        raise ValueError(f'{path}: no qpos')
    qpos = np.asarray(z['qpos'])
    if qpos.ndim != 4 or qpos.shape[-1] != 26:
        raise ValueError(f'{path}: qpos must be (K,T,E,26), got {qpos.shape}')
    K, T, E, _ = qpos.shape
    d = dict(path=os.path.abspath(path), qpos=qpos, K=K, T=T, E=E)
    if 'qvel' in z.files:
        d['qvel'] = np.asarray(z['qvel'])
    else:
        warn.append('qvel missing (not used by the metrics)')
    for key in ('absorbing', 'alive', 'env_done'):
        if key in z.files:
            a = np.asarray(z[key]).astype(bool)
            if a.shape != (K, T, E):
                err.append(f'{key} must be (K,T,E)={(K, T, E)}, got {a.shape}')
            d[key] = a
    if 'absorbing' not in d and 'alive' not in d:
        err.append('neither absorbing nor alive present')
    if 'absorbing' not in d and not err:
        warn.append('absorbing missing: falls come from alive and pelvis tilt only')
        d['absorbing'] = np.zeros((K, T, E), bool)
    if 'alive' not in d and not err:
        warn.append('alive missing: derived from absorbing')
        first = np.where(d['absorbing'].any(1), d['absorbing'].argmax(1), T)          # (K,E)
        d['alive'] = np.arange(T)[None, :, None] < first[:, None, :]
    if 'cond' in z.files:
        c = np.asarray(z['cond'], np.float32)
        if c.ndim == 2 and c.shape[0] == K:
            warn.append('cond is (K,d); broadcast to (K,T,d)')
            c = np.repeat(c[:, None, :], T, axis=1)
        if c.ndim != 3 or c.shape[:2] != (K, T):
            err.append(f'cond must be (K,T,d), got {c.shape}')
        d['cond'] = c
    else:
        warn.append('cond missing: d = 0 assumed')
        d['cond'] = np.zeros((K, T, 0), np.float32)
    d['cond_dim'] = int(d['cond'].shape[-1]) if d['cond'].ndim == 3 else 0
    defaults = dict(cond_names=[f'cond{k}' for k in range(K)], target_style=['unknown'] * K, text=[''] * K)
    for key, dflt in defaults.items():
        if key in z.files:
            v = _str_list(z[key])
            if len(v) != K:
                err.append(f'{key} must have length K={K}, got {len(v)}')
            d[key] = v
        else:
            warn.append(f'{key} missing: default {dflt[0]!r}')
            d[key] = list(dflt)
    d['switch_step'] = (np.asarray(z['switch_step']).astype(int).reshape(-1) if 'switch_step' in z.files
                        else np.full(K, -1))
    d['alpha'] = (np.asarray(z['alpha'], float).reshape(-1) if 'alpha' in z.files else np.full(K, np.nan))
    d['interp_group'] = _str_list(z['interp_group']) if 'interp_group' in z.files else ['default'] * K
    for key in ('switch_step', 'alpha'):
        if len(d[key]) != K:
            err.append(f'{key} must have length K={K}')
    for key in ('start_clip', 'start_frame'):
        d[key] = np.asarray(z[key]).astype(int).reshape(-1) if key in z.files else np.full(E, -1)
        if len(d[key]) != E:
            err.append(f'{key} must have length E={E}')
    for key in ('start_clip_k', 'start_frame_k'):
        if key in z.files:
            d[key] = np.asarray(z[key]).astype(int)
            if d[key].shape != (K, E):
                err.append(f'{key} must be (K,E)')
    if 'fps' in z.files:
        d['fps'] = _scalar(z, 'fps', 100.0, float)
    else:
        warn.append('fps missing: 100 assumed')
        d['fps'] = 100.0
    d['method'] = _scalar(z, 'method', os.path.splitext(os.path.basename(path))[0], str)
    d['seed'] = _scalar(z, 'seed', 0, int)
    if 'train_seed' in z.files:
        d['train_seed'] = _scalar(z, 'train_seed', 0, int)
    else:
        warn.append(f'train_seed missing: the rollout seed ({d["seed"]}) is used as the training seed')
        d['train_seed'] = d['seed']
    d['agent_path'] = _scalar(z, 'agent_path', '', str)          # file name (older files: maybe an absolute path)
    d['agent_sha1'] = _scalar(z, 'agent_sha1', '', str)          # '' = unknown (older files)
    d['traj_path'] = _scalar(z, 'traj_path', '', str)
    d['traj_sha1'] = _scalar(z, 'traj_sha1', '', str)
    try:                                    # recorder details (rollout_eval.py); used for the report notes
        d['meta'] = json.loads(str(z['meta_json'])) if 'meta_json' in z.files else {}
    except ValueError:
        d['meta'] = {}
    if not isinstance(d['meta'], dict):
        d['meta'] = {}
    goal = (d['meta'].get('agent') or {}).get('goal_type')
    if goal and goal != 'NoGoal':
        warn.append(f'WARNING goal_type {goal}: the policy observes the reference motion, so it is not comparable '
                    f'with NoGoal methods; retrain with goal_type NoGoal')
    for key in ('q_logits', 'actions'):
        if key in z.files:
            d[key] = z[key]
    for k, t in enumerate(d.get('target_style', [])):
        if t not in TARGETS:
            err.append(f'target_style[{k}] = {t!r} not in {TARGETS}')
        if t in SWITCH_TARGETS and not 0 < d['switch_step'][k] < T:
            err.append(f'condition {k} is a switch ({t}) but switch_step = {d["switch_step"][k]}')
    if len(set(d['cond_names'])) != len(d['cond_names']):
        warn.append('cond_names not unique: made unique by appending #k')
        d['cond_names'] = [f'{n}#{k}' for k, n in enumerate(d['cond_names'])]
    if err:
        raise ValueError(f'{path}: ' + '; '.join(err))
    d['warnings'] = warn
    return d


def save_rollout(path, compress=True, **f):
    """Write a contract file. Strings become unicode arrays, so the file loads with allow_pickle=False.
    agent_path / traj_path are stored as file names (agent_sha1 / traj_sha1, when not given, are computed from a path
    with a folder that names an existing file, so the identity is kept), and local paths in meta_json as file names."""
    for k in ('agent_path', 'traj_path'):
        if f.get(k) is not None:
            p, h = str(np.asarray(f[k])), k.replace('_path', '_sha1')
            if f.get(h) is None and re.search(r'[\\/]', p) and os.path.isfile(p):
                f[h] = sha1_file(p)
            f[k] = file_name(p)
    if f.get('meta_json') is not None:
        s = str(np.asarray(f['meta_json']))
        try:
            f['meta_json'] = json.dumps(scrub_tree(json.loads(s)))
        except ValueError:
            f['meta_json'] = scrub_text(s)
    out = {}
    for k, v in f.items():
        if v is None:
            continue
        if isinstance(v, str):
            out[k] = np.array(v)
        elif isinstance(v, (list, tuple)) and len(v) and isinstance(v[0], str):
            out[k] = np.array(v, dtype=str)
        else:
            out[k] = np.asarray(v)
    for k in ('qpos', 'qvel', 'cond', 'q_logits', 'actions'):
        if k in out:
            out[k] = out[k].astype(np.float32)
    for k in ('absorbing', 'alive', 'env_done'):
        if k in out:
            out[k] = out[k].astype(bool)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    (np.savez_compressed if compress else np.savez)(path, **out)
    load_rollout(path)                      # round trip check
    return path


# ------------------------------------------------------------------------------------------------ no local paths
# scrub_text replaces each local path in a text by its file name, in five steps (README 'No local paths'):
#  1. a URL-encoded path (%5C, %2F or %3A in it) is decoded first;
#  2. a quoted text ('...' or "...", as in repr, exception texts and JSON) that starts with a path root (C:\ C:/,
#     \\server //server, /folder/, ~/ ~name/, ../, also after file:) or with a known folder becomes its file name as
#     a whole, whatever its folder names hold;
#  3. outside quotes, a path from a known folder (the working, home and temp folders and the paths the caller names,
#     also JSON- or repr-escaped, without the drive or as /c/... /mnt/c/...) or from a sure root (a drive, \\server,
#     ~ or ~name, /home/NAME, /Users/NAME, /c/Users/NAME, C:Users\NAME, ../) runs on to the last \ or / before the
#     end of the line, a tab or one of : " < > | ? * (and ' when the path follows a '), whatever else its folder
#     names hold; the file name after that separator ends at a space or one of ' " < > | ? * , ; ) ] };
#  4. any other absolute path (/opt/x/y, \folder\x, cfg:/data/x): a folder name ends at one of
#     ' " < > | ? * , ; ) ] }, an unbalanced '(' or a space before them;
#  5. this machine's user name as a path part ('Users/NAME/x', 'D:\NAME') takes the path around it with it, and
#     '~NAME' or a quoted 'NAME' becomes '~'.
# Separators may repeat, so the escaped forms of a Windows path (repr, JSON: 'C:\\Users\\me\\x.pkl') are found too.
_STOP = r"'\"<>|?*,;)\]}"
_APOS = r"(?<=\w)'(?=\w)"                                                        # O'Brien
_PAREN = r"\([^\n\\/:(" + _STOP + r"]*\)"                                        # (Work)
_PCX = r"(?:[^\s\\/" + _STOP + "]|" + _APOS + ")"                               # character of a file name
_DEND = r"(?:[^\s\\/:(" + _STOP + "]|" + _PAREN + ")"                           # first / last piece of a folder name
_DIR = _DEND + r"(?:(?:[^\n\\/:(" + _STOP + "]|" + _APOS + "|" + _PAREN + ")*" + _DEND + ")?"   # folder name
_ESC = r"""(?=[\\/]+(?!["']))"""                    # a separator, not the \ of an escaped quote (\" in JSON)
_TAIL = r"(?:[\\/]+" + _DIR + _ESC + r")*(?:[\\/]+(?!['\"])" + _PCX + "*)?"     # /folder/.../name
_ROOTS = r"(?:home|Users|tmp|private|var|mnt|media|Volumes|root|opt|srv)"       # POSIX roots found after a colon
_ABS_SPAN = re.compile(                     # step 4: absolute paths of any OS and their escaped forms
    r'(?<![\w.])[A-Za-z]:(?=[\\/])' + _TAIL                                       # C:\... C:/... C:\\...
    + r'|(?<![\w.:\\/])[\\/]{2,}' + _PCX + r'+(?=[\\/])' + _TAIL                  # \\server\share\... //server/...
    + r'|(?<![\w.\\/~-])(?=[\\/]' + _PCX + r'+[\\/])' + _TAIL                     # /opt/x, \folder\x, cfg:/data/x
    + r'|(?:(?<=:)|(?<=:/)|(?<=://))(?=[\\/]' + _ROOTS + r'[\\/])' + _TAIL        # file:///home/me
    + r'|(?<![\w.])~[\w.-]*(?=[\\/])' + _TAIL                                     # ~/..., ~name/...
    + r'|(?<![\w.~\\/-])(?:\.[\\/]+)?\.\.(?=[\\/])' + _TAIL)                      # ../x: leaves its folder
# step 3: below a known folder or a sure root a folder name holds any character but a tab and : " < > | ? *, and
# no ' when the path follows a ' (a quoted text that step 2 did not take ends there)
_SQ = r"(?:(?<=')(?P<sq>)|(?<!'))"
_GDIR = r"""(?:(?(sq)[^\\/\t\r\n:"<>|?*']|[^\\/\t\r\n:"<>|?*]))+"""
_GNAME = r"(?:(?(sq)[^\s\\/" + _STOP + "]|" + _PCX + "))*"
_GTAIL = r"(?:[\\/]+" + _GDIR + _ESC + r")*(?:[\\/]+(?!['\"])" + _GNAME + ")?"  # /any folder/.../name
_DRIVE = (r'(?:(?:[\\/]{2,}[?.][\\/]+)?[A-Za-z]:[\\/]*'                         # C:\ C: \\?\C:\
          r'|(?:[\\/]+(?:(?:mnt|cygdrive)[\\/]+)?[A-Za-z](?=[\\/]))?[\\/]+)')    # /c/ /mnt/c/ /cygdrive/c/ \
_SURE = re.compile(_SQ + r'(?:(?<![\w.])(?:[\\/]{2,}[?.][\\/]+)?[A-Za-z]:(?=[\\/])'   # C:\ C:/ C:\\ \\?\C:\
                   r'|(?<![\w.:\\/])[\\/]{2,}(?:[?.][\\/]+UNC[\\/]+)?[^\s\\/:"<>|?*\']+(?=[\\/])'  # \\server //server
                   r'|(?<![\w.])~[\w.-]*(?=[\\/])'                              # ~/x, ~name/x
                   r'|(?<![\w.~\\/-])(?:\.[\\/]+)?\.\.(?=[\\/])'                # ../x: leaves its folder
                   r'|(?<![\w.$\\/~-])' + _DRIVE + r'(?:home|Users)(?=[\\/]+[^\s\\/' + _STOP + r']))'  # /home/NAME
                   + _GTAIL, re.I)
_QUOTED = re.compile(r'''(?<![\w\\])(['"])((?:\\.|(?!\1)[^\\\n])*)\1(?!\w)''')   # step 2: '...' or "..." (escapes)
_ROOT_AT = re.compile(r'(?:file:/*)?(?:[A-Za-z]:[\\/]|[\\/]{2,}[^\s\\/]|[\\/][^\s\\/]+[\\/]|~[\w.-]*[\\/]'
                      r'|(?:\.[\\/]+)?\.\.[\\/])')
_URL_PATH = re.compile(r'''[^\s'"<>|]*%(?:5[cC]|2[fF]|3[aA])[^\s'"<>|]*''')      # step 1
_HOME = re.compile(r'(?:' + _DRIVE + r')?(?:users|home)[\\/]+[^\\/]+[\\/]*|~[^\\/]*[\\/]*', re.I)


def file_name(p):
    """File name of a path written on any OS ('C:\\runs\\a.pkl', '/home/me/a.pkl', 'a.pkl' -> 'a.pkl'; URL-encoded
    paths are decoded). A home folder itself ('C:\\Users\\me', '/c/Users/me', '~me') and a last part that is this
    machine's user name become '~'."""
    s = str(p or '').strip()
    if re.search(r'%(?:5c|2f|3a)', s, re.I):
        s = urllib.parse.unquote(s)
    if _HOME.fullmatch(s) or (s and os.path.normcase(s.rstrip('\\/')) ==
                              os.path.normcase(os.path.expanduser('~').rstrip('\\/'))):
        return '~'
    name = re.split(r'[\\/]', re.sub(r'^[A-Za-z]:', '', s).rstrip('\\/'))[-1]
    return '~' if name.lower() in {u.lower() for u in user_names()} else name


def is_abs_path(p):
    """True for an absolute path of any OS (C:\\..., C:/..., \\\\server\\..., /...), as older files store them."""
    return bool(re.match(r'[A-Za-z]:[\\/]|[\\/]', str(p or '')))


def sha1_file(path):
    """Hex sha1 of a file's bytes (identity of an agent pkl or a trajectory without its path)."""
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


_PKL_SHA1 = {}


def known_sha1(path, sha1=''):
    """The agent identity of a record: its agent_sha1 (lower case), or for an older record without one, the sha1 of
    the pkl at its absolute agent_path when that pkl is on this machine; '' = unknown."""
    if sha1:
        return str(sha1).lower()
    p = str(path or '')
    if is_abs_path(p) and p.lower().endswith('.pkl') and os.path.isfile(p):
        key = os.path.normcase(os.path.abspath(p))
        if key not in _PKL_SHA1:
            _PKL_SHA1[key] = sha1_file(p)
        return _PKL_SHA1[key]
    return ''


def local_roots():
    """This machine's working, home and temp folders: always scrubbed (any path below them, with any characters in
    the folder names, becomes its file name)."""
    try:
        cwd = os.getcwd()
    except OSError:
        cwd = ''
    return cwd, os.path.expanduser('~'), tempfile.gettempdir()


def _escaped(p):
    """p as a text may show it: as is, JSON-escaped (ensure_ascii: \\u00eb) and as in repr / ascii() (\\xeb)."""
    return {p, json.dumps(p)[1:-1], repr(p)[1:-1], ascii(p)[1:-1]}


@functools.lru_cache(maxsize=32)
def _known_re(known):
    """One pattern (step 3) for the given local paths (a tuple; as given and absolute) and anything below them, in
    their escaped forms too; a path with a drive also without it, drive-relative (C:x) or as /c/..., /mnt/c/..."""
    with_drive, other = set(), set()
    for k in known:
        for f in (k, os.path.abspath(k)):
            f = f.rstrip('\\/')
            if len(f) <= 3 or not re.search(r'[\\/]', f):
                continue
            drive = re.match(r'[A-Za-z]:', f) is not None
            for g in _escaped(f[2:] if drive else f):
                body = r'[\\/]+'.join(re.escape(x) for x in re.split(r'[\\/]+', g) if x)
                if drive:
                    with_drive.add(body)
                elif body:
                    other.add((r'[\\/]+' if re.match(r'[\\/]', g) else '') + body)
    alts = sorted(other, key=len, reverse=True)
    if with_drive:
        alts.insert(0, _DRIVE + '(?:' + '|'.join(sorted(with_drive, key=len, reverse=True)) + ')')
    if not alts:
        return None
    return re.compile(_SQ + r'(?<![\w.$])(?:' + '|'.join(alts) + r')(?=[\\/]|(?!' + _PCX + '))' + _GTAIL, re.I)


def _rx(known):
    """The pattern of the `known` paths plus local_roots() (a pattern made here passes through)."""
    if isinstance(known, re.Pattern):
        return known
    return _known_re(tuple(str(k) for k in (known or ()) if k) + tuple(r for r in local_roots() if r))


@functools.lru_cache(maxsize=4)
def _user_re(names):
    """Step 5: this machine's user name as a path part (with the path around it), as '~NAME', or quoted."""
    if not names:
        return None
    u = '(?:' + '|'.join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + ')'
    part = r'(?:(?<=[\\/])~?' + u + r'(?![\w.-])|(?<![\w.-])~?' + u + r'(?=[\\/]))'
    return re.compile(r'''(?P<q>['"])~?''' + u + r'''(?P=q)|(?<![\w.~-])~''' + u + r'''(?![\w.-])|[^\s'"<>|]*'''
                      + part + r'''[^\s'"<>|]*''', re.I)


def _scrub(s, rx):
    """The five steps of scrub_text on s (rx: the pattern of the known folders, or None)."""
    def url(m):                             # 1. decoded only when it held a local path
        d = urllib.parse.unquote(m.group(0))
        c = _scrub(d, rx)
        return c if c != d else m.group(0)

    def quoted(m):                          # 2. a quoted path as a whole
        q, body = m.group(1), m.group(2)
        if _ROOT_AT.match(body) or (rx is not None and rx.match(body)):
            return q + file_name(body) + q
        return m.group(0)
    s = _URL_PATH.sub(url, s)
    s = _QUOTED.sub(quoted, s)
    for p in ([rx] if rx is not None else []) + [_SURE, _ABS_SPAN]:      # 3. and 4.
        s = p.sub(lambda m: file_name(m.group(0)), s)
    ur = _user_re(tuple(user_names()))                                     # 5.
    return s if ur is None else ur.sub(lambda m: m.group('q') + '~' + m.group('q') if m.group('q')
                                       else file_name(m.group(0)), s)


def scrub_text(s, known=()):
    """s with every local path in it replaced by its file name (the five steps above): below the `known` paths (also
    relative ones, e.g. a script's arguments) and local_roots() whatever the folder names hold, any absolute path of
    any OS and its escaped forms, a path that climbs to a parent folder ('../x'), and the user name as a path part.
    Other relative paths stay."""
    return _scrub(str(s), _rx(known))


def _is_path_arg(v, rx):
    """Is a command-line value a local path: a known one, an absolute one, one with '..', or one that exists here?"""
    if re.match(r'[A-Za-z]:([\\/]|$)', v):
        return True
    if not re.search(r'[\\/]', v):
        return False
    return bool((rx is not None and rx.fullmatch(v)) or is_abs_path(v) or '..' in re.split(r'[\\/]+', v)
                or os.path.exists(v))


def scrub_argv(argv, known=()):
    """Command-line tokens for a record: a token (or the value of --opt=value) that is a local path (see _is_path_arg)
    becomes its file name; other tokens (numbers, names such as --method A/B, code maps such as code0=neutral) pass
    scrub_text."""
    rx = _rx(known)
    out = []
    for t in argv:
        t = str(t)
        opt, eq, val = t.partition('=') if t.startswith('-') else ('', '', t)
        if not eq:
            opt, val = '', t
        out.append(opt + eq + (file_name(val) if _is_path_arg(val, rx) else scrub_text(val, rx)))
    return out


def scrub_tree(x, known=()):
    """scrub_text on every string (dict keys too) of a JSON-like value."""
    rx = _rx(known)
    if isinstance(x, dict):
        return {(scrub_text(k, rx) if isinstance(k, str) else k): scrub_tree(v, rx) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [scrub_tree(v, rx) for v in x]
    return scrub_text(x, rx) if isinstance(x, str) else x


def user_names():
    """This machine's user name and the name of its home folder (they can differ); names shorter than 3 characters
    are left out (too many false hits)."""
    names = {os.path.basename(os.path.expanduser('~').rstrip('\\/'))}
    try:
        names.add(getpass.getuser())
    except Exception:                       # noqa: BLE001  (no USER / LOGNAME and no passwd entry, e.g. a container)
        pass
    return sorted(n for n in names if len(n) >= 3)


def same_agent(path_a, sha1_a, path_b, sha1_b):
    """Do two records name the same agent? True / False, or None when they cannot tell.
    1. both have an agent_sha1: equal hashes;  2. else both agent_path absolute (older files): the same normalised
    absolute path, as before;  3. else None (the caller falls back to method and training seed). A bare file name
    alone never proves identity. Callers pass known_sha1() as the hash, so an older record whose pkl is on this
    machine is identified by that pkl's sha1."""
    if sha1_a and sha1_b:
        return str(sha1_a).lower() == str(sha1_b).lower()
    if is_abs_path(path_a) and is_abs_path(path_b):
        return os.path.normcase(os.path.abspath(path_a)) == os.path.normcase(os.path.abspath(path_b))
    return None
