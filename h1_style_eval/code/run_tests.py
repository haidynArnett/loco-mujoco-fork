"""Tests of the evaluator on the expert data and on synthetic rollouts; outputs go to ../examples/.

  test1_expert         expert windows as rollouts must reproduce the oracle
  test2_stress         Neutral legs + March arms, 0.8x / 1.2x playback, 1-3 deg joint noise
  test3_interp_switch  synthetic alpha sweeps (smooth and step) and command switches at 10 s
  test4_edge           all episodes fall within 1 s, unconditioned K=1 d=0, NaN frames, unnamed codes + map_codes,
                       text conditions (M6)
  test 5 (log only)    regressions of the review fixes: survival-curve median time to fall, zero root quaternion,
                       no CI from fewer than 5 episodes, goal_type warning, alpha sweep with an end without strides
  test 6 (log only)    regressions of the second review: rho CI with a thin alpha, FD CI with --boot 100, median time
                       to fall over files with different horizons, seeds with different E, two seeds of one pkl with
                       one label, unused JSON map, signed turn rate in the M5 classifier
  test 7 (log only)    agent identity and local paths: code maps matched by agent_sha1 (two agents saved under one
                       file name in different folders), older files with absolute agent paths, files that cannot tell
                       the agent, one pkl recorded before and after agent_sha1, disagreeing maps of two agents for a
                       file that cannot tell its agent, a file recorded with another agent's map, an empty map before
                       a full one, a file that needs no map, two calibrations of one agent that disagree, an older
                       calibration file whose pkl is on this machine (map_codes.py --out into a new folder),
                       render_rollout key.csv names; privacy canary: every file that make_test_rollouts,
                       rollout_io.save_rollout, map_codes, evaluate and render_rollout write from a temp folder whose
                       name holds a marker, spaces, quotes, brackets, ',', ';', '&', '#', '%', '@', '=' and a non-ASCII
                       letter, the notes evaluate prints, and the published test outputs hold no marker, user name,
                       home folder or local path (check_rollout_file.markers); local paths in exception texts, repr,
                       JSON (escaped or not), unquoted text and the user-name forms are cleaned up, and
                       check_rollout_file finds them
Also checks the built-in H1 leg kinematics against MuJoCo when mujoco and the H1 model are available.
Writes examples/test_log.txt (PASS / FAIL per check with the measured values; SKIP lines for the parts that need the
H1 model or mujoco when they are missing, counted in the last line). The inputs (OUT/inputs/) are removed at the end,
also after an error; test 7 works in a temp folder. With --keep-inputs they stay (inputs/ is then scanned for local
paths too).
Usage: python run_tests.py [--out DIR] [--keep-inputs]
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import warnings
import zlib

import numpy as np

import check_rollout_file
import evaluate as ev
import gait_metrics as gm
import make_test_rollouts as mt
import map_codes
import rollout_eval
import rollout_io
import style_metrics as sm

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = []
CANARY = 'CANARY_7Qm'                      # marker in the temp folder name of the privacy test
HOSTILE = " Zoë's (W), R&D #1 100% @x=y [v2] "   # characters of real folder names that a clean-up must not stop at


def check(name, ok, detail):
    line = f'{"PASS" if ok else "FAIL"}  {name}: {detail}'
    LOG.append(line)
    print(line, flush=True)
    return ok


def run_eval(files, out, extra=()):
    return ev.main([*files, '--out', out, *extra])


def row(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k].astype(str) == str(v)).to_numpy()
    return df[m].iloc[0]


# ------------------------------------------------------------------------------------------------ privacy check
CLEANUP = []                                # test input folders removed at the end, also after an error


def cleanup():
    while CLEANUP:
        shutil.rmtree(CLEANUP.pop(), ignore_errors=True)


def markers(canary=None):
    """(label, pattern) of what no written file may hold: check_rollout_file.markers (a detector of its own, not the
    clean-up in rollout_io): local paths of any form, the home and temp folders, the user name as a path part,
    AppData, and the canary."""
    return check_rollout_file.markers([canary] if canary else [])


def json_strings(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from json_strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from json_strings(v)
    elif isinstance(x, str):
        yield x


def file_texts(path):
    """What a written file holds, for the privacy check: the strings of an npz and of a JSON file (meta_json and JSON
    parsed: their raw text, with escapes such as \\u00e9, is checked for the markers only, as bytes), a text file,
    the text chunks of a PNG; then every other file as raw bytes (checked for the markers only)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npz':
        with np.load(path, allow_pickle=False) as z:
            for k in z.files:
                if z[k].dtype.kind in 'US':
                    for s in np.atleast_1d(z[k]).ravel().tolist():
                        s = s.decode('utf-8', 'replace') if isinstance(s, bytes) else str(s)
                        meta = None
                        if k == 'meta_json':
                            try:
                                meta = json.loads(s)
                            except ValueError:
                                pass
                        if meta is None:
                            yield s
                        else:
                            yield from json_strings(meta)
                            yield s.encode('utf-8')
        return
    with open(path, 'rb') as f:
        data = f.read()
    if ext == '.json':
        yield from json_strings(json.loads(data.decode('utf-8')))
        yield data
        return
    if ext in ('.csv', '.md', '.txt'):
        yield data.decode('utf-8', 'replace')
        return
    i = 8 if data[:8] == b'\x89PNG\r\n\x1a\n' else len(data)
    while i + 8 <= len(data):                     # PNG chunks: tEXt, zTXt, iTXt hold text
        n, kind = int.from_bytes(data[i:i + 4], 'big'), data[i + 4:i + 8]
        if kind in (b'tEXt', b'zTXt', b'iTXt'):
            key, _, txt = data[i + 8:i + 8 + n].partition(b'\0')
            if kind == b'zTXt':
                txt = zlib.decompress(txt[1:])
            elif kind == b'iTXt':
                comp, txt = txt[:1] == b'\1', txt[2:].split(b'\0', 2)[-1]
                txt = zlib.decompress(txt) if comp else txt
            yield (key + b' ' + txt).decode('utf-8', 'replace')
        i += 12 + n
    yield data


def leaks(piece, marks):
    """Labels of the markers found in a string; in raw bytes only those of this machine and the canary (the general
    path forms, check_rollout_file.PATH_FORMS, are looked for in text only)."""
    if isinstance(piece, bytes):
        s = piece.decode('latin-1')
        return {lab for lab, rx in marks if lab not in check_rollout_file.PATH_FORMS and rx.search(s)}
    return check_rollout_file.privacy_hits(piece, marks)


def scan(root, marks):
    """(number of files, [(file relative to root, labels)]) for the files under root with a marker or a path."""
    hits, n = [], 0
    for d, _, fs in os.walk(root):
        for fn in sorted(fs):
            p, n = os.path.join(d, fn), n + 1
            try:
                found = set().union(*[leaks(s, marks) for s in file_texts(p)])
            except Exception as e:                # an unreadable file counts as a hit
                found = {f'unreadable ({type(e).__name__})'}
            if found:
                hits.append((os.path.relpath(p, root).replace('\\', '/'), sorted(found)))
    return n, hits


def copy_rollout(src, path, **kw):
    """A copy of a rollout file with fields replaced (None = left out), written as is (no rollout_io clean-up)."""
    z = dict(np.load(src, allow_pickle=False))
    for k, v in kw.items():
        if v is None:
            z.pop(k, None)
        else:
            z[k] = np.array(v)
    np.savez_compressed(path, **z)
    return path


def escaped_paths(can):
    """Texts that hold a local path under the folder `can` the way real notes show one: a failed native load (pickle
    names a missing class; the module repr has the escaped path), a FileNotFoundError, repr and ascii(), str() of a
    list, JSON with and without ASCII escapes, an unquoted path, a UNC path in repr, a '../' path, a POSIX path after a
    colon; and this machine's user name in forms an older clean-up missed: '~NAME/', a file URI, URL-encoded, MSYS
    (/c/Users/NAME), a drive whose last part is the name, C:Users\\NAME (no separator after the drive), Users/NAME/."""
    bs = '\\'
    sub = os.path.join(can, f"in 'q' ;x {{y}} (old {CANARY}")    # quotes, brackets and the marker in a folder name
    mod = types.ModuleType('h1_canary_methods')
    mod.__file__ = os.path.join(sub, 'methods', 'lang method.py')
    sys.modules[mod.__name__] = mod
    native = 'native load failed'
    try:
        pickle.loads(b'c' + mod.__name__.encode() + b'\nMissingNet\n.')
    except Exception as e:                        # noqa: BLE001  (AttributeError: Can't get attribute ... <module ...>)
        native = f'native load with InfoGAILJax failed ({type(e).__name__}: {e}); using the portable loader'
    finally:
        sys.modules.pop(mod.__name__, None)
    p = os.path.join(sub, 'data', 'vocab.txt')
    u = os.path.basename(os.path.expanduser('~').rstrip(bs + '/'))
    return [native, f'native class not available: FileNotFoundError: '
                    f'{FileNotFoundError(2, "No such file or directory", p)}', f'loaded {p!r}', f'loaded {ascii(p)}',
            f'files {[p, os.path.join(can, "x.npz")]}', json.dumps({'p': p}), json.dumps({'p': p}, ensure_ascii=False),
            f'skipped {p} (no such file), then {os.path.join(can, "x.npz")}; done',
            'see ' + repr(bs * 2 + 'srv' + bs + 'share' + bs + os.path.basename(can) + bs + 'x.npz'),
            'see ' + os.path.relpath(p, os.path.join(os.path.dirname(can), 'elsewhere')),
            'search path:/home/' + os.path.basename(can) + '/x.pkl',
            f'from ~{u}/runs/agent.pkl', f'opened file:///C:/Users/{u}/runs/agent.pkl',
            f'url C%3A%5CUsers%5C{u}%5Cruns%5Cagent.pkl', f'msys /c/Users/{u}/runs/agent.pkl',
            f'saved to D:{bs}{u}', f'saved to C:Users{bs}{u}{bs}agent.pkl', f'relative Users/{u}/agent.pkl']


def privacy_canary(can, xml):
    """Write with every writer from the folder `can` (its name and those of the input and output folders hold the
    marker) and scan the files written and the notes evaluate.py prints. Returns dict(n = number of files, hits,
    notes = number of printed notes, rc = render exit codes, forms = escaped_paths(can), left / missed = forms that
    keep a marker or a path after rollout_io.scrub_text / in which check_rollout_file finds nothing, warned =
    check_rollout_file's local-path WARN on a file with the forms whose drive letters were cut (an older clean-up left
    that), and on the copy saved by rollout_io.save_rollout)."""
    cin, cout = os.path.join(can, f'in, R&D [1] {CANARY}'), os.path.join(can, f'out; {{v2}} {CANARY}')
    os.makedirs(cin, exist_ok=True)
    P = mt.build_all(os.path.join(cout, 'synthetic'))             # make_test_rollouts -> rollout_io.save_rollout
    cpkl = os.path.join(cin, 'agents', 'run 1', mt.SYNTH_AGENT)
    ctraj = os.path.join(cin, 'data', 'h1 neutral march.npz')
    cmap = os.path.join(cin, 'maps', 'code map.json')
    for p_ in (cpkl, ctraj):
        os.makedirs(os.path.dirname(p_), exist_ok=True)
        with open(p_, 'wb') as f:
            f.write(b'stand-in')
    forms = escaped_paths(can)
    # an older recording with local paths everywhere (agent_path, traj_path, argv, notes, code map, nested values)
    meta = dict(argv=['--agent', cpkl, f'--traj={ctraj}', '--code-map', cmap, '--out', os.path.join(cout, 'x.npz')],
                agent=dict(goal_type='NoGoal', notes=[f'the agent was trained on {ctraj}, which differs from --traj '
                                                      f'{os.path.join(cin, "h1.npz")}', *forms]),
                env=dict(agent_traj_path=ctraj, more=[{os.path.join(cin, 'runs'): os.getcwd()}, os.path.expanduser('~'),
                                                      cpkl + '.log']),
                traj=dict(path=ctraj), code_map=dict(spec=cmap, seed=1000, warnings=[f'see {cmap}', *forms]))
    old = dict(agent_path=cpkl, agent_sha1=None, traj_path=ctraj, meta_json=json.dumps(meta))
    old_rec = copy_rollout(P['edge_codes_test'], os.path.join(cin, 'old_recording.npz'), **old)
    old_cal = copy_rollout(P['edge_codes_calib'], os.path.join(cin, 'old_calibration.npz'), **old)
    saved = rollout_io.save_rollout(os.path.join(cout, 'saved.npz'), **dict(np.load(old_rec, allow_pickle=False)))
    cut = copy_rollout(saved, os.path.join(cin, 'drive_letters_cut.npz'), meta_json=json.dumps(
        dict(agent=dict(notes=[re.sub(r'(?<![\w.])[A-Za-z]:', '', s) for s in forms]))))

    def warned(path):                             # check_rollout_file: the local-path check is a WARN
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            check_rollout_file.check_file(path)
        return 'WARN  no local paths' in buf.getvalue()
    map_codes.main([P['edge_codes_calib'], old_cal, '--out', os.path.join(cout, 'code_map.json')])
    tiny = [shutil.copy(os.path.join(gm.EVAL_ROOT, 'examples', t), cin) for t in
            ('tiny_infogail_E4_3s.npz', 'tiny_condvec_E4_3s.npz')
            if os.path.exists(os.path.join(gm.EVAL_ROOT, 'examples', t))]
    printed = io.StringIO()                       # the notes evaluate.py prints carry no local path either
    with contextlib.redirect_stdout(printed):
        run_eval([P['edge_codes_test'], P['edge_codes_sweep_switch'], P['edge_text'], old_rec, *tiny],
                 os.path.join(cout, 'eval'), ['--code-map', os.path.join(cout, 'code_map.json'), '--boot', '200',
                                              '--prompts', os.path.join(cin, 'no prompts here.json')])
    printed = [ln for ln in printed.getvalue().splitlines() if ln.startswith('[note]')]
    render = [[old_rec, '--cond', 'code0', 'code1', '--filmstrip', '2', '--seconds', '0.2', '--out',
               os.path.join(cout, 'render', 'strip.png')],
              [old_rec, '--cond', 'code0', 'code1', '--seconds', '0.3', '--out-fps', '10', '--no-labels',
               '--clips-dir', os.path.join(cout, 'render', 'clips')]]
    rc = [subprocess.run([sys.executable, '-X', 'utf8', os.path.join(HERE, 'render_rollout.py'), *r_, '--start', '2',
                          '--width', '160', '--height', '120', *(['--xml', xml] if xml else [])],
                         capture_output=True).returncode for r_ in render]
    marks = markers(CANARY)
    n, hits = scan(cout, marks)
    shown = sorted(set().union(*[leaks(ln, marks) for ln in printed]))
    return dict(n=n, hits=hits + ([('notes printed by evaluate.py', shown)] if shown else []), notes=len(printed),
                rc=rc, forms=forms, warned=(warned(cut), warned(saved)),
                left=[i for i, s in enumerate(forms) if leaks(rollout_io.scrub_text(s), marks)],
                missed=[i for i, s in enumerate(forms) if not check_rollout_file.privacy_hits(s)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=os.path.join(gm.EVAL_ROOT, 'examples'))
    ap.add_argument('--keep-inputs', action='store_true')
    a = ap.parse_args()
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    os.makedirs(a.out, exist_ok=True)
    t_all = time.time()
    ref = sm.load_reference(os.path.join(gm.REFERENCE_DIR, 'expert_reference.json'))
    fm = ref['feature_medians']

    # kinematics
    xml = gm._first_existing([os.environ.get('H1_XML'), os.path.join(gm.EVAL_ROOT, '..', 'h1m', 'unitree_h1', 'h1.xml')])
    if xml is None:
        try:
            import loco_mujoco
            cand = os.path.join(os.path.dirname(loco_mujoco.__file__), 'models', 'unitree_h1', 'h1.xml')
            xml = cand if os.path.exists(cand) else None
        except ImportError:
            pass
    if xml:
        try:
            ep, er = gm.verify_fk(xml)
            check('leg kinematics vs mujoco.mj_kinematics', max(ep, er) < 1e-9, f'max |diff| pos {ep:.1e} m, rot {er:.1e}')
        except ImportError:
            LOG.append('SKIP  leg kinematics check (mujoco not installed)')
    else:
        LOG.append('SKIP  leg kinematics check (H1 xml not found; set H1_XML)')

    # inputs
    expert = os.path.join(gm.REFERENCE_DIR, 'expert_rollouts_20s.npz')
    if not os.path.exists(expert):
        subprocess.run([sys.executable, os.path.join(HERE, 'make_expert_rollouts.py')], check=True)
    inp = os.path.join(a.out, 'inputs')
    if not a.keep_inputs:
        CLEANUP.append(inp)
    P = mt.build_all(inp)

    # ---------------------------------------------------------------- test 1: expert as rollout
    t0 = time.time()
    R = run_eval([expert], os.path.join(a.out, 'test1_expert'))
    t_expert = time.time() - t0
    E, S, M = R['EP'], R['summary'], R['methods']
    for style, lo, hi, nlo, nhi in (('neutral', -0.06, 0.02, 10, 12), ('stomp', 0.92, 1.11, 12, 17)):
        e = E[E['cond'] == style]
        check(f'expert {style}: stride accuracy', row(S, cond=style)['stride_acc'] == 1.0,
              f'{row(S, cond=style)["stride_acc"]:.3f} (oracle 1.0)')
        check(f'expert {style}: episode median stomp', e['median_stomp'].between(lo, hi).all(),
              f'{e["median_stomp"].min():.3f}..{e["median_stomp"].max():.3f} (expected about {lo}..{hi})')
        check(f'expert {style}: strides per 20 s window', e['n_strides'].between(nlo, nhi).all(),
              f'{e["n_strides"].tolist()} (expected {nlo}-{nhi})')
        check(f'expert {style}: no falls, all walking and style successes',
              (~e['fall']).all() and e['walk_success'].all() and e['style_success'].astype(bool).all(),
              f'falls {int(e["fall"].sum())}, walking {e["walk_success"].mean():.2f}, success '
              f'{e["style_success"].astype(float).mean():.2f}')
    mp = row(M, seed='pooled')
    check('expert: balanced stride accuracy / commanded-style success', mp['balanced_stride_acc'] == 1.0 and
          mp['style_success'] == 1.0, f'{mp["balanced_stride_acc"]:.2f} / {mp["style_success"]:.2f}')
    check('expert: speed+turn classifier near chance', 0.3 <= mp['nuisance_bacc'] <= 0.7,
          f'balanced accuracy {mp["nuisance_bacc"]:.2f} (chance 0.5)')
    for s in ('neutral', 'stomp'):
        r = row(S, cond=s)
        check(f'expert {s}: Frechet distance vs same-n noise floor', r['fd_commanded'] <= r['fd_floor_p95'],
              f'{r["fd_commanded"]:.2f} vs floor median {r["fd_floor_median"]:.2f} / p95 {r["fd_floor_p95"]:.2f} '
              f'(n = {int(r["fd_n"])}; the windows are part of the reference set, so below the floor)')
    LOG.append(f'INFO  runtime on the expert file (10 episodes x 20 s): gait {R["times"]["gait"]:.1f} s, '
               f'statistics {R["times"]["stats"]:.1f} s, figures + report {R["times"]["out"]:.1f} s, '
               f'total {t_expert:.1f} s')

    # training seeds: two files that differ only in train_seed are two seeds (mean +- SD), not one pooled seed
    z = dict(np.load(expert, allow_pickle=False))
    seed_files = []
    for ts in (0, 1):
        p = os.path.join(inp, f'expert_train_seed{ts}.npz')
        np.savez_compressed(p, **dict(z, train_seed=np.int64(ts), method=np.array('expert_seeds')))
        seed_files.append(p)
    Rs = run_eval(seed_files, os.path.join(inp, 'train_seeds'), ['--no-figures', '--boot', '200'])
    Ms = Rs['methods']
    mp = row(Ms, seed='pooled')
    check('training seeds come from train_seed', sorted(Ms['seed'].astype(str)) == ['0', '1', 'pooled'] and
          mp['n_seeds'] == 2 and mp['fall_rate_seed_sd'] == 0 and np.isfinite(mp['balanced_stride_acc_seed_mean']),
          f'methods.csv rows {sorted(Ms["seed"].astype(str))}, n_seeds {int(mp["n_seeds"])}, balanced stride accuracy '
          f'over seeds {mp["balanced_stride_acc_seed_mean"]:.2f} +- {mp["balanced_stride_acc_seed_sd"]:.2f}')

    # ---------------------------------------------------------------- test 2: stress
    R = run_eval([P['stress']], os.path.join(a.out, 'test2_stress'))
    S = R['summary']
    clean = {s: row(S, cond=s) for s in ('neutral', 'stomp')}
    r = row(S, cond='neutral_legs_march_arms')
    check('Neutral legs + March arms: stomp ignores the arms', abs(r['median_stomp']) < 0.1,
          f'median stomp {r["median_stomp"]:.3f}, stride accuracy vs the March command {r["stride_acc"]:.2f}')
    check('Neutral legs + March arms: elbow shows up in M4', abs(r['elbow_bend_deg'] - fm['stomp']['elbow_bend_deg']) < 5,
          f'elbow bend {r["elbow_bend_deg"]:.1f} deg (expert March {fm["stomp"]["elbow_bend_deg"]:.1f}, Neutral '
          f'{fm["neutral"]["elbow_bend_deg"]:.1f}); knee {r["knee_max_deg"]:.1f} (expert Neutral '
          f'{fm["neutral"]["knee_max_deg"]:.1f}, March {fm["stomp"]["knee_max_deg"]:.1f}), '
          f'FD to Neutral {r["fd_vs_neutral"]:.1f} (floor {clean["neutral"]["fd_floor_median"]:.2f})')
    for s in ('neutral', 'stomp'):
        for rate in (0.8, 1.2):
            r = row(S, cond=f'{s}_x{rate:g}')
            ratio = r['cadence_spm'] / clean[s]['cadence_spm']
            check(f'{s} at {rate:g}x playback', r['stride_acc'] >= 0.95 and abs(ratio - rate) < 0.03 * rate and
                  abs(r['median_stomp'] - clean[s]['median_stomp']) < 0.1,
                  f'stride accuracy {r["stride_acc"]:.2f}, median stomp {r["median_stomp"]:.3f} (clean '
                  f'{clean[s]["median_stomp"]:.3f}), cadence {r["cadence_spm"]:.1f} = {ratio:.3f} x clean, '
                  f'FD {r["fd_commanded"]:.2f}')
        for deg in (1, 2, 3):
            r = row(S, cond=f'{s}_noise{deg}deg')
            check(f'{s} with {deg} deg joint noise', r['stride_acc'] >= 0.95,
                  f'stride accuracy {r["stride_acc"]:.2f}, strides {int(r["n_strides"])} (clean '
                  f'{int(clean[s]["n_strides"])}), median stomp {r["median_stomp"]:.3f} (clean '
                  f'{clean[s]["median_stomp"]:.3f}), FD {r["fd_commanded"]:.2f} (floor p95 {r["fd_floor_p95"]:.2f})')

    # ---------------------------------------------------------------- test 3: interpolation and switching
    R = run_eval([P['interp'], P['switch']], os.path.join(a.out, 'test3_interp_switch'))
    C, I, W = R['interp_curves'], R['interp'], R['switching']
    c = row(C, seed=0, interp_group='smooth')
    check('smooth sweep: monotone and even', c['spearman_medians'] >= 0.95 and c['jump_ratio'] <= 0.2,
          f'Spearman rho {c["spearman_medians"]:.2f} (episodes {c["spearman_episodes"]:.2f}), largest jump / span '
          f'{c["jump_ratio"]:.3f} (0.1 = even ramp), span {c["span"]:.2f}')
    I0 = I[(I['seed'].astype(str) == '0') & (I['interp_group'] == 'smooth')]
    at = np.isclose(I0['alpha'].astype(float), 0.7)
    check('smooth sweep: fall rate per alpha', (I0.loc[at, 'fall_rate'] == 0.25).all() and
          (I0.loc[~at, 'fall_rate'] == 0).all(),
          f'{I0.loc[at, "fall_rate"].iloc[0]:.2f} at alpha 0.7 (one injected fall in 4 episodes), '
          f'max {I0.loc[~at, "fall_rate"].max():.2f} elsewhere')
    c = row(C, seed=0, interp_group='step')
    check('step sweep: flagged as a jump', c['jump_ratio'] >= 0.9,
          f'largest jump / span {c["jump_ratio"]:.2f} between alpha {c["max_jump_between"]}, rho {c["spearman_medians"]:.2f}')
    # March -> Neutral: the first cycle after the switch is an irregular transition step that the stride rules reject
    # in 3 of 4 episodes; it counts as not new-style, so the median latency is 1 cycle there
    for cond, lat, rej in (('neutral_to_march', 0, False), ('march_to_neutral', 1, True)):
        w = row(W, seed=0, cond=cond)
        check(f'switch {cond} (motion switches at the next left touch-down)',
              w['switched_rate'] == 1 and w['no_fall_after_switch_rate'] == 1 and w['latency_strides_median'] == lat
              and (w['post_rejected_cycles'] > 0) == rej,
              f'switched {w["switched_rate"]:.2f}, latency {w["latency_strides_median"]:.0f} cycles / '
              f'{w["latency_s_median"]:.2f} s, rejected cycles after the switch {int(w["post_rejected_cycles"])} of '
              f'{int(w["post_cycles"])}, accuracy before {w["pre_acc"]:.2f} after {w["post_acc"]:.2f}')
    w = row(W, seed=0, cond='neutral_to_march_2s_late')
    check('switch with the motion 2 s late', w['switched_rate'] == 1 and w['latency_strides_median'] >= 1 and
          1.5 <= w['latency_s_median'] <= 3.5,
          f'latency {w["latency_strides_median"]:.0f} cycles / {w["latency_s_median"]:.2f} s')

    # ---------------------------------------------------------------- test 4: edge cases
    out4 = os.path.join(a.out, 'test4_edge')
    R = run_eval([P['edge_all_fall'], P['edge_gail_like'], P['edge_nan'], P['edge_codes_test'], P['edge_text']], out4)
    E, M = R['EP'], R['methods']
    e = E[E['method'] == 'falls_within_1s']
    mp = row(M, method='falls_within_1s', seed='pooled')
    check('every episode falls within 1 s', mp['fall_rate'] == 1 and e['n_strides'].sum() == 0 and
          mp['walk_success_rate'] == 0 and mp['style_success'] == 0,
          f'fall rate {mp["fall_rate"]:.2f}, median time to fall {mp["time_to_fall_median_s"]:.2f} s, strides '
          f'{int(e["n_strides"].sum())}, walking {mp["walk_success_rate"]:.2f}, success {mp["style_success"]:.2f}, '
          f'balanced stride accuracy {mp["balanced_stride_acc"]} (no strides)')
    mp = row(M, method='gail_like', seed='pooled')
    check('unconditioned K=1, d=0 (scored as if commanded with each style)',
          mp['balanced_stride_acc'] == 0.5 and mp['style_success'] == 0.5,
          f'balanced stride accuracy {mp["balanced_stride_acc"]:.2f}, commanded-style success {mp["style_success"]:.2f}')
    e = E[E['method'] == 'nan_frames']
    nf = e[e['fall_cause'] == 'nonfinite']
    check('NaN frames end the episode as a failure', len(nf) == 3 and
          e.loc[(e['cond'] == 'neutral') & (e['episode'] == 2), 'fall_cause'].iloc[0] == 'absorbing' and
          sorted(nf['t_fall_s'].round(2).tolist()) == [5.0, 8.0, 15.0],
          f'{len(nf)} episodes ended by non-finite qpos at {nf["t_fall_s"].tolist()} s (injected at 15, 8 and 5 s); '
          f'NaN after a real fall ignored (cause absorbing)')
    if os.path.exists(os.path.join(gm.EVAL_ROOT, 'prompts', 'text_eval.json')):
        mp = row(M, method='text_like', seed='pooled')
        check('text conditions (M6): training templates vs held-out paraphrases',
              mp['template_balanced_stride_acc'] == 1 and mp['heldout_balanced_stride_acc'] == 0.5 and
              mp['template_n_texts'] == 2 and mp['heldout_n_texts'] == 2,
              f'templates: {mp["template_n_texts"]} texts, balanced stride accuracy '
              f'{mp["template_balanced_stride_acc"]:.2f}; held-out: {mp["heldout_n_texts"]} texts, '
              f'{mp["heldout_balanced_stride_acc"]:.2f} (the March paraphrase is walked Neutral); the text in neither '
              f'list is left out of M6')
    else:
        LOG.append('SKIP  text conditions (M6): prompts/text_eval.json not found')
    mp = row(M, method='infogail_like', seed='pooled')
    check('unnamed codes without a map: no M2', not np.isfinite(mp['balanced_stride_acc']),
          f'balanced stride accuracy {mp["balanced_stride_acc"]}, fall rate {mp["fall_rate"]:.2f}')
    G = gm.GaitAnalyzer(params=ref['params'], ref_medians=ref['stomp_reference_medians'])
    m = map_codes.map_file(P['edge_codes_calib'], G, dict(ev.CFG), ref['train_templates'])
    with open(os.path.join(out4, 'code_map.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(maps=[m]), f, indent=1)
    check('map_codes on the calibration run', m['mapping'] == {'code0': 'stomp', 'code1': 'neutral'},
          f'mapping {m["mapping"]}, margin {m["margin"]:.2f}, stability {m["stability"]:.2f}')
    R = run_eval([P['edge_codes_test'], P['edge_codes_sweep_switch']], os.path.join(out4, 'codes_mapped'),
                 ['--code-map', os.path.join(out4, 'code_map.json')])
    mp = row(R['methods'], seed='pooled')
    check('unnamed codes with the calibration map', mp['balanced_stride_acc'] == 1.0 and mp['n_base_episodes'] == 6,
          f'balanced stride accuracy {mp["balanced_stride_acc"]:.2f}, success {mp["style_success"]:.2f} '
          f'({int(mp["n_base_episodes"])} base episodes of the test file; the alpha 0 / 1 sweep ends of the other '
          f'file are labelled by condition vector and used in M7 only, not counted twice)')
    R2 = run_eval([P['edge_codes_test']], os.path.join(out4, 'codes_text_map'),
                  ['--code-map', f'infogail_like@1000:{",".join(f"{k}={v}" for k, v in m["mapping"].items())}',
                   '--no-figures', '--boot', '200'])
    mp2 = row(R2['methods'], seed='pooled')
    try:
        run_eval([P['edge_codes_test']], os.path.join(a.out, 'inputs', 'refused'),
                 ['--code-map', 'infogail_like@0:code0=stomp,code1=neutral', '--no-figures'])
        refused = False
    except SystemExit:
        refused = True
    check('map_codes.py text form in evaluate.py (SEED = calibration rollout seed)',
          mp2['balanced_stride_acc'] == 1.0 and refused,
          f'"infogail_like@1000:..." gives balanced stride accuracy {mp2["balanced_stride_acc"]:.2f}; a map with the '
          f'test run\'s rollout seed (@0) is {"refused" if refused else "NOT refused"}')
    c = row(R['interp_curves'], seed=3, interp_group='code0>code1')
    check('code sweep oriented by the mapped ends', c['endpoints'] == 'stomp>neutral' and c['spearman_medians'] == 1,
          f'ends {c["endpoints"]}, oriented Spearman rho {c["spearman_medians"]:.2f}, span {c["span"]:.2f}')
    W = R['switching']
    w1, w2 = row(W, seed=3, cond='switch code0>code1'), row(W, seed=3, cond='switch code1>code0')
    warned = any('was labelled' in n for n in R['notes'])
    check('code switches labelled by vector (one producer label was wrong)',
          w1['target'] == 'stomp>neutral' and w2['target'] == 'neutral>stomp' and warned and
          w1['switched_rate'] == 1 and w2['switched_rate'] == 1,
          f'{w1["target"]} (labelled neutral>stomp by the producer, warning {"given" if warned else "missing"}) and '
          f'{w2["target"]} (unlabelled); switched {w1["switched_rate"]:.2f} / {w2["switched_rate"]:.2f}, latency '
          f'{w1["latency_strides_median"]:.0f} / {w2["latency_strides_median"]:.0f} cycles')

    # ---------------------------------------------------------------- test 5: regressions of the review fixes
    # expert file: Neutral episode 0 gets a zero root quaternion at 1 s, episodes 1-4 fall (absorbing) at 2, 3, 6, 8 s;
    # the 5 March episodes never fall. A goal_type in meta_json that is not NoGoal must give a warning.
    zf = {k: np.array(v) for k, v in z.items()}
    zf['qpos'] = zf['qpos'].copy()
    zf['qpos'][0, 100:, 0, 3:7] = 0.0
    zf['absorbing'] = zf['absorbing'].copy()
    for e, f0 in ((1, 200), (2, 300), (3, 600), (4, 800)):
        zf['absorbing'][0, f0:, e] = True
    zf['method'] = np.array('review_fixes')
    zf['meta_json'] = np.array(json.dumps({'agent': {'goal_type': 'GoalTrajMimic'}}))
    p_fix = os.path.join(inp, 'review_fixes.npz')
    np.savez_compressed(p_fix, **zf)
    # alpha sweep whose alpha = 1 end falls at 1 s in every episode (no strides at that end)
    zi = dict(np.load(P['interp'], allow_pickle=False))
    k1 = int(np.flatnonzero((zi['interp_group'].astype(str) == 'smooth') & np.isclose(zi['alpha'].astype(float), 1))[0])
    zi['absorbing'] = zi['absorbing'].copy()
    zi['absorbing'][k1, 100:, :] = True
    zi['method'] = np.array('interp_missing_end')
    p_int = os.path.join(inp, 'interp_missing_end.npz')
    np.savez_compressed(p_int, **zi)
    R = run_eval([p_fix, p_int], os.path.join(inp, 'review_fixes'), ['--no-figures'])
    E, S, M = R['EP'], R['summary'], R['methods']
    mp = row(M, method='review_fixes', seed='pooled')
    tf = sorted(E.loc[(E['method'] == 'review_fixes') & E['fall'], 't_fall_s'].round(2).tolist())
    check('median time to fall = survival-curve median (5 of 10 episodes fall)',
          mp['time_to_fall_median_s'] == 8.0 and not mp['time_to_fall_censored'],
          f'{mp["time_to_fall_median_s"]:.1f} s (falls at {tf} s, 5 episodes reach 20 s; the plain median of the 10 '
          f'times would be 14.0 s), censored {bool(mp["time_to_fall_censored"])}')
    e0 = E[(E['method'] == 'review_fixes') & (E['cond'] == 'neutral') & (E['episode'] == 0)].iloc[0]
    check('zero root quaternion ends the episode', e0['fall_cause'] == 'bad_quaternion' and e0['t_fall_s'] == 1.0,
          f'cause {e0["fall_cause"]} at {e0["t_fall_s"]:.2f} s (zeroed at 1 s)')
    sn, ss = row(S, method='review_fixes', cond='neutral'), row(S, method='review_fixes', cond='stomp')
    check('no CI when fewer than 5 episodes carry the value (survivors)',
          np.isfinite(sn['stride_acc']) and not np.isfinite(sn['stride_acc_lo']) and
          np.isfinite(sn['fall_rate_lo']) and np.isfinite(ss['stride_acc_lo']),
          f'Neutral: {int(sn["n_strides"])} strides from {int(sn["n_slots_with_strides"])} of 5 episodes, stride accuracy '
          f'{sn["stride_acc"]:.2f} with CI [{sn["stride_acc_lo"]}, {sn["stride_acc_hi"]}], fall rate '
          f'{sn["fall_rate"]:.2f} [{sn["fall_rate_lo"]:.2f}, {sn["fall_rate_hi"]:.2f}]; March: 5 of 5 episodes, '
          f'stride accuracy CI [{ss["stride_acc_lo"]:.2f}, {ss["stride_acc_hi"]:.2f}]')
    check('goal_type other than NoGoal is flagged', any('goal_type GoalTrajMimic' in n for n in R['notes']),
          'warning ' + ('given' if any('goal_type GoalTrajMimic' in n for n in R['notes']) else 'MISSING'))
    c = row(R['interp_curves'], method='interp_missing_end', seed=0, interp_group='smooth')
    check('alpha sweep with an end that has no strides: no span, no jump ratio',
          c['n_alpha_with_strides'] == 10 and not np.isfinite(c['span']) and not np.isfinite(c['jump_ratio']) and
          np.isfinite(c['spearman_medians']),
          f'alphas with strides {int(c["n_alpha_with_strides"])} of {int(c["n_alpha"])}, span {c["span"]}, largest jump '
          f'/ span {c["jump_ratio"]}, Spearman rho {c["spearman_medians"]:.2f} over the alphas with strides')

    # ---------------------------------------------------------------- test 6: regressions of the second review
    t6 = os.path.join(inp, 't6')
    os.makedirs(t6, exist_ok=True)
    (qn, _), _ = mt.load_clips()[0]
    G6 = gm.GaitAnalyzer(params=ref['params'], ref_medians=ref['stomp_reference_medians'])

    def save6(name, Qs, names, targets, **kw):
        p = os.path.join(t6, name + '.npz')
        extra = {k: kw.pop(k) for k in ('meta_json',) if k in kw}
        f = mt.fields([np.asarray(q, np.float32) for q in Qs], names, targets, **kw)
        f['qpos'] = f['qpos'].astype(np.float32)
        T6 = f['qpos'].shape[1]
        f['cond'] = f['cond'] if kw.get('cond') is not None else np.zeros((len(Qs), T6, 0), np.float32)
        np.savez_compressed(p, **{k: (np.array(v) if isinstance(v, (str, list)) else v)
                                  for k, v in f.items() if v is not None}, **extra)
        return p

    def fall_from(q, f0):                     # pelvis drops to 0.5 m and the joints freeze from frame f0
        q = q.copy()
        q[f0:] = q[f0]
        q[f0:, 2] = 0.5
        return q

    # (a) alpha sweep (E = 8) whose alpha 0.5 keeps strides in only 3 episodes (5 fall at 1 s) and walks like alpha 0
    W8 = [mt.win(qn, 1000 * e) for e in range(8)]
    st8 = [G6.analyze(x, mt.FPS).stance for x in W8]
    al = np.round(np.linspace(0, 1, 11), 2)
    Qa, ab, alv = [], np.zeros((11, mt.T, 8), bool), np.ones((11, mt.T, 8), bool)
    for i, a_ in enumerate(al):
        eps = [mt.swing_boost(x, s_, 0.0 if a_ == 0.5 else a_) for x, s_ in zip(W8, st8)]
        if a_ == 0.5:
            for e in range(3, 8):
                eps[e] = fall_from(eps[e], 100)
                ab[i, 100:, e], alv[i, 100:, e] = True, False
        Qa.append(np.stack(eps, 1))
    p_dip = save6('alpha_dip', Qa, [f'alpha={a_:.2f}' for a_ in al],
                  ['neutral' if a_ == 0 else 'stomp' if a_ == 1 else 'unknown' for a_ in al], method='alpha_dip',
                  cond=np.stack([np.repeat([[1 - a_, a_]], mt.T, 0) for a_ in al]).astype(np.float32), alpha=al,
                  absorbing=ab, alive=alv, interp_group=['ramp'] * 11)
    # (b) two files of one method and seed with different horizons: 4 non-falls of 3 s, 4 falls at 10 s
    W4 = [mt.win(qn, 2000 * e) for e in range(4)]
    p_h3 = save6('horizon_3s', [np.stack([x[:300] for x in W4], 1)], ['neutral'], ['neutral'], method='mixed_horizon')
    ab4 = np.zeros((1, mt.T, 4), bool)
    ab4[:, 1000:] = True
    p_h20 = save6('horizon_20s_falls', [np.stack([fall_from(x, 1000) for x in W4], 1)], ['neutral'], ['neutral'],
                  method='mixed_horizon', absorbing=ab4, alive=~ab4)
    # (c) training seeds with E = 5 and E = 3; (d) two seeds of one pkl, both labelled training seed 0
    zs = {k: np.array(v) for k, v in z.items()}
    zs['method'] = np.array('seeds_diff_E')
    p_e5 = os.path.join(t6, 'seedE5.npz')
    np.savez_compressed(p_e5, **zs)
    z3 = dict(zs, train_seed=np.int64(1))
    for k in ('qpos', 'qvel', 'absorbing', 'alive', 'env_done'):
        z3[k] = zs[k][:, :, :3]
    for k in ('start_clip', 'start_frame'):
        z3[k] = zs[k][:3]
    for k in ('start_clip_k', 'start_frame_k'):
        z3[k] = zs[k][:, :3]
    p_e3 = os.path.join(t6, 'seedE3.npz')
    np.savez_compressed(p_e3, **z3)
    p_ix = []
    for ix in (0, 1):
        zi_ = dict(zs, method=np.array('one_pkl_two_seeds'), agent_path=np.array('multi_seed_agent.pkl'),
                   meta_json=np.array(json.dumps({'agent': {'train_seed_index': ix, 'goal_type': 'NoGoal'}})))
        p_ix.append(os.path.join(t6, f'index{ix}.npz'))
        np.savez_compressed(p_ix[-1], **zi_)
    # (e) the same Neutral windows with a turn of +30 deg/s (labelled neutral) and -30 deg/s (labelled stomp)

    def add_turn(q, rate):
        q = q.copy()
        th = np.radians(rate) * np.arange(len(q)) / mt.FPS
        d = np.diff(q[:, :2], axis=0)
        c, s = np.cos(th[1:]), np.sin(th[1:])
        q[1:, :2] = q[0, :2] + np.cumsum(np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], 1), 0)
        cz, sz = np.cos(th / 2), np.sin(th / 2)
        w_, x_, y_, z_ = q[:, 3].copy(), q[:, 4].copy(), q[:, 5].copy(), q[:, 6].copy()
        q[:, 3], q[:, 4], q[:, 5], q[:, 6] = cz * w_ - sz * z_, cz * x_ - sz * y_, cz * y_ + sz * x_, cz * z_ + sz * w_
        return q
    W5 = [mt.win(qn, 2000 * e) for e in range(5)]
    p_turn = save6('turn_confound', [np.stack([add_turn(x, r_) for x in W5], 1) for r_ in (30, -30)],
                   ['left_turn', 'right_turn'], ['neutral', 'stomp'], method='turn_confound')
    R6 = run_eval([p_dip, p_h3, p_h20, p_e5, p_e3, *p_ix, p_turn], os.path.join(t6, 'out'), ['--no-figures'])
    M6, C6, B6 = R6['methods'], R6['interp_curves'], R6['by_target']
    c = row(C6, method='alpha_dip', seed=0, interp_group='ramp')
    ia = row(R6['interp'], method='alpha_dip', seed=0, alpha=0.5)
    check('rho CI n/a when an alpha has strides from fewer than 5 episodes',
          np.isfinite(c['spearman_medians']) and not np.isfinite(c['spearman_medians_lo']) and
          not np.isfinite(c['jump_ratio_lo']),
          f'alpha 0.5: {int(ia["n_strides"])} strides, fall rate {ia["fall_rate"]:.2f}; rho {c["spearman_medians"]:.2f} '
          f'with CI [{c["spearman_medians_lo"]}, {c["spearman_medians_hi"]}] (before the fix: [1.00, 1.00], which '
          f'excluded the point value), largest jump / span {c["jump_ratio"]:.2f}')
    mh = row(M6, method='mixed_horizon', seed='pooled')
    check('median time to fall over files with different horizons (Kaplan-Meier)',
          mh['time_to_fall_median_s'] == 10.0 and not mh['time_to_fall_censored'],
          f'{mh["time_to_fall_median_s"]:.2f} s, censored {bool(mh["time_to_fall_censored"])} (4 episodes end at their '
          f'3 s horizon, 4 fall at 10 s; a median with non-falls at their horizon gave 3.00 s)')
    warned_e = [n for n in R6['notes'] if 'seeds_diff_E' in n and 'different numbers of episodes' in n]
    warned_i = [n for n in R6['notes'] if 'one_pkl_two_seeds' in n and '--train_seed_index' in n]
    check('warnings: seeds with different E; two seeds of one pkl with one --train-seed label',
          len(warned_e) == 1 and len(warned_i) == 1,
          f'{len(warned_e)} and {len(warned_i)} warnings: ' + ' / '.join(n[:110] for n in warned_e + warned_i))
    mt6 = row(M6, method='turn_confound', seed='pooled')
    Sb = R6['ST'][R6['ST']['method'] == 'turn_confound']
    two = sm.grouped_cv_balanced_acc(Sb[['speed_m_s', 'turn_rate_deg_s']], Sb['target'] == 'stomp',
                                     Sb['slot'].astype(str))
    bl, br = row(B6, method='turn_confound', seed='pooled', target='neutral'), \
        row(B6, method='turn_confound', seed='pooled', target='stomp')
    check('M5 classifier sees the turning direction (signed turn rate)',
          mt6['nuisance_bacc'] >= 0.65 and mt6['nuisance_bacc'] >= two + 0.2 and
          bl['turn_rate_signed_deg_s'] > 0 > br['turn_rate_signed_deg_s'],
          f'same Neutral windows turned +30 / -30 deg/s: balanced accuracy {mt6["nuisance_bacc"]:.2f} with the signed '
          f'turn rate ({two:.2f} with speed and unsigned turn rate only); median signed turn rate '
          f'{bl["turn_rate_signed_deg_s"]:+.1f} / {br["turn_rate_signed_deg_s"]:+.1f} deg/s, stride accuracy '
          f'{bl["stride_acc"]:.2f} / {br["stride_acc"]:.2f}')
    Rb = run_eval(seed_files, os.path.join(t6, 'boot100'), ['--no-figures', '--boot', '100'])
    mb = row(Rb['methods'], seed='pooled')
    check('Frechet CI with --boot 100 (fewer than the 200 FD replicates)',
          np.isfinite(mb['fd_neutral_lo']) and np.isfinite(mb['fd_stomp_lo']),
          f'FD to Neutral {mb["fd_neutral"]:.2f} [{mb["fd_neutral_lo"]:.2f}, {mb["fd_neutral_hi"]:.2f}], to March '
          f'{mb["fd_stomp"]:.2f} [{mb["fd_stomp_lo"]:.2f}, {mb["fd_stomp_hi"]:.2f}] (before the fix: n/a below '
          f'--boot 190)')
    other = os.path.join(t6, 'map_other_agent.json')
    with open(os.path.join(out4, 'code_map.json'), encoding='utf-8') as f:
        mo = json.load(f)
    mo['maps'][0]['agent_sha1'] = hashlib.sha1(b'another agent').hexdigest()     # same pkl name, another agent
    with open(other, 'w', encoding='utf-8') as f:
        json.dump(mo, f)
    Ru = run_eval([P['edge_codes_test']], os.path.join(t6, 'unused_map'), ['--no-figures', '--code-map', other])
    unused = [n for n in Ru['notes'] if 'not used' in n]
    Rm = run_eval([P['edge_codes_test']], os.path.join(t6, 'used_map'),
                  ['--no-figures', '--code-map', os.path.join(out4, 'code_map.json')])
    shown = [n for n in Rm['notes'] if 'code map' in n and 'margin' in n]
    check('JSON map: unused map reported; a used one shows margin and stability',
          len(unused) == 1 and len(shown) >= 1,
          f'{unused[0][:120] if unused else "no warning"} ...; {shown[0][:150] if shown else "no margin"} ...')

    # ---------------------------------------------------------------- test 7: agent identity, no local paths
    # two agents saved under one file name in different folders: only agent_sha1 tells them apart. The folder is a
    # temp folder outside the repository: the older-format map below holds a real absolute path.
    t7 = tempfile.mkdtemp(prefix='h1_eval_t7_')
    if a.keep_inputs:
        print('test 7 folder kept:', t7)
    else:
        CLEANUP.append(t7)
    pkl, sha = {}, {}
    for ab in 'ab':
        pkl[ab] = os.path.join(t7, f'run_{ab}', mt.SYNTH_AGENT)
        os.makedirs(os.path.dirname(pkl[ab]), exist_ok=True)
        with open(pkl[ab], 'wb') as f:
            f.write(f'stand-in pkl of agent {ab}'.encode())
        sha[ab] = rollout_io.sha1_file(pkl[ab])

    def save7(src, name, **kw):                   # a copy of a synthetic file with other fields (None = left out)
        return copy_rollout(src, os.path.join(t7, name + '.npz'), **kw)

    def map7(name, maps):
        p = os.path.join(t7, name + '.json')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(dict(maps=maps), f)
        return p

    def code_map_rec(spec, agent):    # rollout_eval.py --code-map: (mapping, warned, recorded spec, agent_match)
        buf, used = io.StringIO(), {}
        with contextlib.redirect_stdout(buf):
            mp_ = rollout_eval.parse_code_map(spec, ['code0', 'code1'], agent, 0, 3, used=used)
        return mp_, 'WARNING' in buf.getvalue(), used.get('spec'), used.get('agent_match')

    m_a = map_codes.map_file(save7(P['edge_codes_calib'], 'calib_a', agent_sha1=sha['a']), G, dict(ev.CFG),
                             ref['train_templates'])
    map_a = map7('map_a', [m_a])
    test_ab = [save7(P['edge_codes_test'], f'test_{ab}', agent_sha1=sha[ab]) for ab in 'ab']
    R7 = run_eval(test_ab, os.path.join(t7, 'two_agents'), ['--no-figures', '--boot', '200', '--code-map', map_a])
    E7 = R7['EP']
    tg = {ab: sorted(set(E7.loc[E7['file'] == f'test_{ab}.npz', 'target'].astype(str))) for ab in 'ab'}
    two = [n for n in R7['notes'] if 'different agents' in n]
    check('code map matched by agent_sha1: two agents saved as one file name in different folders',
          m_a['agent_path'] == mt.SYNTH_AGENT and m_a['agent_sha1'] == sha['a'] and tg['a'] == ['neutral', 'stomp']
          and tg['b'] == ['unknown'] and len(two) == 1,
          f'map_codes.py names the agent {m_a["agent_path"]} with sha1 {m_a["agent_sha1"][:12]}...; evaluate.py '
          f'targets of agent a {tg["a"]}, of agent b {tg["b"]} (map not used), {len(two)} warning about files from '
          f'different agents')
    ra, rb = code_map_rec(map_a, pkl['a']), code_map_rec(map_a, pkl['b'])
    check('rollout_eval.py --code-map matched by agent_sha1',
          ra == (m_a['mapping'], False, 'map_a.json', True) and rb[1] and rb[3] is False,
          f'pkl of agent a: map used without a warning, recorded as {ra[2]} with agent_match {ra[3]}; pkl of agent b '
          f'(same file name): {"a warning" if rb[1] else "NO warning"} that no map in the file is of this agent, '
          f'agent_match {rb[3]} recorded')

    # older files: an absolute agent_path and no agent_sha1 match as before
    old = 'C:/runs/seed3/' + mt.SYNTH_AGENT
    test_old = save7(P['edge_codes_test'], 'legacy_test', agent_path=old, agent_sha1=None)
    no_sha = {k: v for k, v in m_a.items() if k != 'agent_sha1'}
    fast = ['--no-figures', '--boot', '200', '--code-map']
    Rl = {tag: run_eval([test_old], os.path.join(t7, f'legacy_{tag}'),
                        fast + [map7(f'legacy_map_{tag}', [dict(no_sha, agent_path=p_)])])
          for tag, p_ in (('same', old), ('other', 'C:/runs/seed4/' + mt.SYNTH_AGENT))}
    bl = {tag: row(R_['methods'], seed='pooled')['balanced_stride_acc'] for tag, R_ in Rl.items()}
    fallback = [n for R_ in Rl.values() for n in R_['notes'] if 'method and training seed only' in n]
    unused_old = [n for n in Rl['other']['notes'] if 'not used' in n]
    leg = map7('legacy_map_abs', [dict(no_sha, agent_path=os.path.abspath(pkl['a']))])
    la, lb = code_map_rec(leg, pkl['a']), code_map_rec(leg, pkl['b'])
    check('older files with an absolute agent_path match as before',
          bl['same'] == 1.0 and not np.isfinite(bl['other']) and len(unused_old) == 1 and not fallback and not la[1]
          and lb[1] and la[3] is True and lb[3] is False,
          f'evaluate.py: the map of the same path is used (balanced stride accuracy {bl["same"]:.2f}), the map of '
          f'another path is not ({bl["other"]}, {len(unused_old)} warning); rollout_eval.py: the pkl at the map\'s '
          f'path {"WARNS" if la[1] else "gets no warning"}, the pkl of agent b '
          f'{"warns" if lb[1] else "gets NO warning"}')

    # files that cannot tell the agent (only the pkl name, or an absolute path against a map with agent_sha1)
    test_bare = save7(P['edge_codes_test'], 'bare_name_test', agent_sha1=None)
    Rx = {tag: run_eval([p_], os.path.join(t7, f'cannot_tell_{tag}'), fast + [map_a])
          for tag, p_ in (('name', test_bare), ('path', test_old))}
    bx = {tag: row(R_['methods'], seed='pooled')['balanced_stride_acc'] for tag, R_ in Rx.items()}
    wx = {tag: [n for n in R_['notes'] if 'method and training seed only' in n] for tag, R_ in Rx.items()}
    check('files that cannot tell the agent: map matched by method and training seed, with a warning',
          bx == {'name': 1.0, 'path': 1.0} and all(len(w) == 1 for w in wx.values()),
          f'balanced stride accuracy {bx["name"]:.2f} (pkl name only) / {bx["path"]:.2f} (older absolute path); '
          + (wx['name'][0][:170] if wx['name'] else 'no warning') + ' ...')

    # an older (absolute path, pkl on this machine) and a new recording of one pkl are one agent; maps of two agents
    # that fit a file by method and training seed only and disagree stop the run; a map of another agent used at
    # recording (rollout_eval.py: meta_json code_map.agent_match False) gives a warning
    mixed = [save7(P['edge_codes_test'], 'mixed_old', agent_path=os.path.abspath(pkl['a']), agent_sha1=None),
             save7(P['edge_codes_test'], 'mixed_new', agent_sha1=sha['a'])]
    pooled = [n for n in run_eval(mixed, os.path.join(t7, 'mixed'), ['--no-figures', '--boot', '200'])['notes']
              if 'different agents' in n]
    m_b = dict(m_a, agent_sha1=sha['b'], mapping={k: {'stomp': 'neutral'}.get(v, 'stomp') for k, v in
                                                  m_a['mapping'].items()})
    try:
        run_eval([test_bare], os.path.join(t7, 'tie'), fast + [map7('maps_disagree', [m_a, m_b])])
        tie_stop = False
    except SystemExit:
        tie_stop = True
    rec_other = save7(P['edge_codes_test'], 'map_of_other_agent_at_recording', meta_json=json.dumps(
        dict(code_map=dict(spec='map_b.json', seed=1000, agent_match=False))))
    other = [n for n in run_eval([rec_other], os.path.join(t7, 'rec_other'), ['--no-figures', '--boot', '200'])['notes']
             if 'calibrated on another agent' in n]
    check('one pkl recorded before and after agent_sha1; disagreeing maps of two agents; another agent\'s map',
          not pooled and tie_stop and len(other) == 1,
          f'an older and a new recording of one pkl: {len(pooled)} warnings about different agents; maps of two '
          f'agents with opposite mappings for a file that cannot tell its agent: '
          f'{"refused" if tie_stop else "NOT refused"}; a file recorded with the map of another agent: '
          f'{len(other)} warning')

    # equally fitting maps: an empty map listed before a full one (the full one is used), a JSON whose only fitting map
    # is empty (the note says so), a file whose conditions all have targets (maps of two agents that disagree do not
    # stop it), two calibrations of one agent that disagree (the first is used, with a note; no stop)
    def cond_targets(R_, f_):
        E_ = R_['EP'][R_['EP']['file'] == os.path.basename(f_)]
        return dict(sorted(set(zip(E_['cond'].astype(str), E_['target'].astype(str)))))

    Re = run_eval([test_ab[0]], os.path.join(t7, 'empty_first'), fast + [map7('empty_first',
                                                                               [dict(m_a, mapping={}), m_a])])
    unused_e = [n for n in Re['notes'] if 'not used' in n]
    empty = [n for n in run_eval([test_ab[0]], os.path.join(t7, 'empty_only'),
                                 fast + [map7('empty_only', [dict(m_a, mapping={})])])['notes'] if 'not used' in n]
    try:
        known = save7(P['edge_codes_test'], 'needs_no_map', agent_sha1=None, target_style=['stomp', 'neutral'])
        R10 = run_eval([known], os.path.join(t7, 'needs_no_map'), fast + [map7('maps_disagree', [m_a, m_b])])
        t10 = cond_targets(R10, 'needs_no_map.npz')
    except SystemExit:
        t10 = 'stopped'
    two_cal = map7('two_calibrations', [m_a, dict(m_a, seed=2000, mapping=m_b['mapping'])])
    t11 = {}
    for tag, f_ in (('pkl name only', test_bare), ('agent_sha1', test_ab[0])):
        try:
            R_ = run_eval([f_], os.path.join(t7, 'two_calibrations_' + tag[:3]), fast + [two_cal])
            t11[tag] = (cond_targets(R_, f_) == m_a['mapping'],
                        len([n for n in R_['notes'] if 'calibrations of one agent' in n]))
        except SystemExit:
            t11[tag] = 'stopped'
    check('code maps: an empty map before a full one, a file that needs no map, two calibrations of one agent',
          cond_targets(Re, test_ab[0]) == m_a['mapping'] and not unused_e and len(empty) == 1
          and '(its mapping is empty)' in empty[0] and t10 == {'code0': 'stomp', 'code1': 'neutral'}
          and t11 == {'pkl name only': (True, 1), 'agent_sha1': (True, 1)},
          f'an empty map listed before a full one: targets {cond_targets(Re, test_ab[0])} ({len(unused_e)} notes on '
          f'unused maps); a JSON with only an empty map: "{empty[0][:120] if empty else "no note"} ..."; a file whose '
          f'conditions all have targets, with disagreeing maps of two agents: {t10}; two calibrations of one agent '
          f'that disagree (first map used, notes): {t11}')

    # an older calibration file (absolute agent_path, no agent_sha1) whose pkl is on this machine: map_codes.py gives
    # the map that pkl's sha1 (and --out may name a new folder), so older and new test files of that pkl match it
    p9 = os.path.join(t7, 'new folder', 'map_of_older_calibration.json')
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            map_codes.main([save7(P['edge_codes_calib'], 'calib_old_a', agent_path=os.path.abspath(pkl['a']),
                                  agent_sha1=None), '--out', p9])
        with open(p9, encoding='utf-8') as f:
            m9 = json.load(f)['maps'][0]
        R9 = run_eval(mixed, os.path.join(t7, 'older_calibration'), fast + [p9])
        t9 = [cond_targets(R9, f_) == m9['mapping'] for f_ in mixed]
        w9 = [n for n in R9['notes'] if 'method and training seed only' in n]
        r9 = code_map_rec(p9, pkl['a'])
    except OSError as e:                          # --out into a folder that does not exist yet
        m9, t9, w9, r9 = {'error': type(e).__name__}, [], [], (None, None, None, None)
    check('older calibration file whose pkl is on this machine: the map carries the pkl\'s sha1',
          m9.get('agent_sha1') == sha['a'] and m9.get('agent_path') == mt.SYNTH_AGENT and t9 == [True, True]
          and not w9 and r9[1] is False and r9[3] is True,
          f'map_codes.py --out into a new folder: {"written" if "mapping" in m9 else m9}; the map names agent '
          f'{m9.get("agent_path")} with sha1 {str(m9.get("agent_sha1"))[:12]}... (the pkl\'s: '
          f'{m9.get("agent_sha1") == sha["a"]}); evaluate.py: an older and a new test file of the pkl get its targets '
          f'{t9}, {len(w9)} warnings about a match by method and training seed only; rollout_eval.py: '
          f'{"a WARNING" if r9[1] else "no warning"}, agent_match {r9[3]}')

    # render_rollout.py key.csv: an input given as a relative path keeps it; two files with one name get their sha1
    if xml:
        for sub_, src in (('runs', P['edge_codes_test']), ('more', P['edge_codes_calib'])):
            os.makedirs(os.path.join(t7, sub_), exist_ok=True)
            shutil.copy(src, os.path.join(t7, sub_, 'x.npz'))
        key12 = {}
        for tag, fs in (('relative', ['runs/x.npz@0', 'more/x.npz@0']),
                        ('absolute', [os.path.join(t7, 'runs', 'x.npz@0'), os.path.join(t7, 'more', 'x.npz@0')])):
            subprocess.run([sys.executable, '-X', 'utf8', os.path.join(HERE, 'render_rollout.py'), *fs, '--match',
                            'index', '--episode', '0', '--seconds', '0.2', '--start', '2', '--width', '96', '--height',
                            '72', '--out-fps', '10', '--no-labels', '--clips-dir', 'clips_' + tag, '--xml',
                            os.path.abspath(xml)], cwd=t7, capture_output=True)
            try:
                with open(os.path.join(t7, 'clips_' + tag, 'key.csv'), encoding='utf-8') as f:
                    key12[tag] = sorted({r_['file'] for r_ in csv.DictReader(f)})
            except OSError:
                key12[tag] = 'no key.csv'
        ab12 = key12['absolute']
        check('render_rollout.py key.csv: relative inputs keep their path, two files of one name get their sha1',
              key12['relative'] == ['more/x.npz', 'runs/x.npz'] and len(ab12) == 2
              and all(re.fullmatch(r'x\.npz#[0-9a-f]{12}', v) for v in ab12),
              f'file column for runs/x.npz and more/x.npz given as relative paths: {key12["relative"]}; given as '
              f'absolute paths: {key12["absolute"]}')
    else:
        LOG.append('SKIP  render_rollout.py key.csv names (H1 xml not found; set H1_XML)')

    # privacy canary: inputs and outputs in a temp folder whose name holds a marker and the characters of real folder
    # names (spaces as in 'C:/Users/Jo Ann', quotes, brackets, ',', ';', '&', '#', '%', '@', '=', a non-ASCII letter)
    can = tempfile.mkdtemp(prefix=CANARY + HOSTILE, suffix=' ' + CANARY)
    try:
        pc = privacy_canary(can, xml)
    finally:
        if a.keep_inputs:
            print('privacy test folder kept:', can)
        else:
            shutil.rmtree(can, ignore_errors=True)
    if any(pc['rc']):
        LOG.append(f'SKIP  render_rollout.py part of the privacy check (exit codes {pc["rc"]}; mujoco or the H1 '
                   f'model missing?)')
    check('no local paths in written files (privacy canary)', not pc['hits'] and pc['n'] >= 20 and pc['notes'] > 0,
          f'{pc["n"]} files written from a temp folder named after a marker (with spaces, quotes, brackets, '
          f'punctuation and a non-ASCII letter) by make_test_rollouts, rollout_io.save_rollout (an older recording '
          f'with local paths in every field, also as exception texts, repr and JSON), map_codes, evaluate (CSV, '
          f'report, figures; with a missing --prompts file) and render_rollout '
          f'({"filmstrip, clips, key.csv" if not any(pc["rc"]) else "skipped"}), and {pc["notes"]} notes printed by '
          f'evaluate: no marker, user name, home folder or local path' +
          (f'; FOUND in {pc["hits"][:8]}' if pc['hits'] else ''))
    check('local paths in exception texts, repr, JSON, unquoted text and user-name forms: cleaned up and found',
          not pc['left'] and not pc['missed'] and pc['warned'] == (True, False),
          f'{len(pc["forms"])} texts (a failed native load naming the module file, FileNotFoundError, repr, ascii(), '
          f'a list, JSON with and without ASCII escapes, an unquoted path, a UNC path, a path that climbs to a parent '
          f'folder, a POSIX home path after a colon, the user name after a tilde, in a file URI, URL-encoded, in an '
          f'MSYS path, as the last part after a drive, after a drive letter without a separator and in a relative '
          f'Users path): '
          f'rollout_io.scrub_text leaves a marker or a path in {len(pc["left"])}, check_rollout_file misses '
          f'{len(pc["missed"])}, '
          f'{"warns" if pc["warned"][0] else "does NOT warn"} on a file with these texts whose drive letters were '
          f'cut, and {"WARNS" if pc["warned"][1] else "does not warn"} on the copy saved by rollout_io.save_rollout')
    marks = markers()
    n_pub, hits = 0, []
    pub = ['test1_expert', 'test2_stress', 'test3_interp_switch', 'test4_edge'] + (['inputs'] if a.keep_inputs else [])
    for d in pub:                                 # inputs/ stays in the repository with --keep-inputs
        n_, h_ = scan(os.path.join(a.out, d), marks)
        n_pub, hits = n_pub + n_, hits + [(f'{d}/{f_}', lab) for f_, lab in h_]
    log_hits = sorted(set().union(*[leaks(l, marks) for l in LOG]))
    check('no local paths in the published test outputs and in this log', not hits and not log_hits and n_pub > 0,
          f'{n_pub} files in {"test1-test4 and inputs" if a.keep_inputs else "test1-test4"} and {len(LOG)} log '
          f'lines: no user name, home folder or local path' +
          (f'; FOUND in {hits[:8]}' if hits else '') + (f'; FOUND in the log: {log_hits}' if log_hits else ''))

    n_fail, n_skip = sum(l.startswith('FAIL') for l in LOG), sum(l.startswith('SKIP') for l in LOG)
    LOG.append(f'{len([l for l in LOG if l[:4] in ("PASS", "FAIL")])} checks, {n_fail} failed' +
               (f', {n_skip} parts skipped (SKIP lines above)' if n_skip else '') +
               f'; total test time {time.time() - t_all:.0f} s')
    with open(os.path.join(a.out, 'test_log.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG) + '\n')
    print(LOG[-1])
    cleanup()
    return n_fail


if __name__ == '__main__':
    try:
        sys.exit(1 if main() else 0)
    finally:                                      # after an error too: no test input is left in the repository
        cleanup()
