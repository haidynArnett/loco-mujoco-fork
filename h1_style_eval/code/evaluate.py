"""Evaluate rollout files (ROLLOUT FILE CONTRACT) with the agreed metric suite M1-M8.

    python evaluate.py ROLLOUT.npz [more.npz ...] --out DIR [--code-map code0=neutral,code1=stomp]

Outputs in DIR
    episodes.csv            one row per episode (M1, per-episode M2/M4/M5 values, switching values)
    strides.csv             one row per stride inside the analysis window
    summary.csv             per (method, seed, condition), with cluster-bootstrap 95% CIs over episodes
    summary_pooled.csv      per (method, condition), seeds pooled (CI stratified by seed) + per-seed mean and SD
    by_target.csv           per (method, seed | pooled, commanded style), over all commanded conditions
    methods.csv             headline per (method, seed | pooled): M1, balanced stride accuracy, commanded-style
                            success, Frechet distances, speed+turn classifier, M6-M8 summaries
    interpolation.csv       per (method, seed | pooled, sweep, alpha);  interpolation_curves.csv  per sweep
    switching.csv           per (method, seed | pooled, switch condition)
    fig_*.png, report.md

Definitions (see README.md for the full text)
    fall: env absorbing flag OR pelvis tilt > 30 deg OR alive False OR non-finite qpos OR a root quaternion whose
    norm is outside 1 +- 0.1; the episode ends there.
    median time to fall: Kaplan-Meier median, each non-fall censored at its own file's horizon (with one horizon:
    the ceil(n/2)-th smallest time, non-falls at the horizon); shown as >= horizon when fewer than half fall.
    analysis window: [2 s, end) where end = horizon, or fall - 0.5 s.
    strides: gait_metrics on all frames before the fall; a stride counts if it starts and ends inside the window.
    walking success: no fall and >= 5 strides in the window.
    commanded-style success: walking success and episode median stomp_score on the commanded side of 0.5.
    switch latency: over the gait cycles (successive left touch-downs) that start after the switch, a cycle that the
    stride rules reject counts as not in the new style; latency = cycles before the first two consecutive
    new-style strides, and the time from the switch to the start of the first of them.
    unit of analysis = episode; CIs: percentile cluster bootstrap over episode slots (one slot = one episode index
    of one file, shared by all conditions of that file, so the paired design is kept), stratified by seed.
    A CI is n/a when fewer than 5 slots carry the value or more than 5% of the bootstrap replicates leave it
    undefined. The Frechet CI repeats the whole estimate (median of 25 draws) in every replicate.
    seed = training seed (file field train_seed; files without it use their rollout seed 'seed').
    base conditions (headline): no switch, not an interior alpha; alpha 0 / 1 sweep ends only when the method +
    training seed has no other base conditions (otherwise they repeat those episodes).

--code-map  NAME=STYLE[,NAME=STYLE]          for every file (target_style 'unknown' conditions only)
            METHOD[@SEED]:NAME=STYLE,...      only for that method; SEED = rollout seed of the calibration run (as
                                              printed by map_codes.py), refused if a file it applies to has that
                                              rollout seed. Text maps are refused when they would apply to several
                                              agents or training seeds: use the JSON.
            FILE.json                         written by map_codes.py (matched by agent and train_seed: same
                                              agent_sha1, for an older file or map the sha1 of its pkl when that
                                              pkl is on this machine, else the same absolute agent_path; when the
                                              files cannot tell, by method and train_seed with a warning); of
                                              equally fitting maps the first with a non-empty mapping is used; two
                                              calibrations of one agent that label a file differently: the first,
                                              with a warning; maps not known to be of one agent: the run stops. Its
                                              condition vectors also label switches and alpha 0 / 1 sweep ends;
                                              refused for a file whose rollout seed is the calibration run's seed
Outputs name files by their file names only (no local paths).
--prompts   FILE.json                         frozen prompt file (default ../prompts/text_eval.json): its held-out
                                              paraphrases are the held-out texts of M6
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

import gait_metrics as gm
import rollout_io
import style_metrics as sm

CFG = dict(warmup_s=2.0, prefall_s=0.5, tilt_deg=30.0, quat_norm_tol=0.1, min_strides=5, switch_window_s=5.0,
           thr=0.5, fd_n=30, fd_reps=100, boot=1000, boot_fd=200, fd_boot_draws=25, ci_min_clusters=5,
           ci_min_share=0.95, in_place_speed=0.25, seed=0)
STYLES = sm.STYLES
ATTRS = sm.ATTRIBUTES + sm.NUISANCE_FEATURES          # M4 + M5 per-stride medians
ATTR_LABEL = dict(knee_max_deg='knee max (deg)', hip_flex_max_deg='hip flexion max (deg)',
                  clearance_cm='swing clearance (cm)', elbow_bend_deg='elbow bend (deg)',
                  cadence_spm='cadence (steps/min)', touchdown_speed_m_s='touch-down speed (m/s)',
                  speed_m_s='speed (m/s)', turn_rate_deg_s='turn rate (deg/s)',
                  turn_rate_signed_deg_s='signed turn rate (deg/s)')
ID_COLS = ['method', 'seed', 'cond']


def log(msg):
    print(msg, flush=True)


def med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def mean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if len(x) else np.nan


def ci_c(boot, n_clusters, cfg=CFG):
    """Bootstrap CI, or (NaN, NaN) when fewer than cfg['ci_min_clusters'] episode slots carry the value (a
    percentile interval over 1-4 clusters looks exact but says nothing) or when more than 1 - ci_min_share of the
    replicates leave it undefined."""
    if n_clusters < cfg['ci_min_clusters']:
        return np.nan, np.nan
    return sm.ci(boot, min_share=cfg['ci_min_share'])


# ----------------------------------------------------------------------------------------------------------------
# code maps (InfoGAIL codes have no names; the mapping comes from a separate calibration run, see map_codes.py)
# ----------------------------------------------------------------------------------------------------------------
def parse_code_maps(values):
    """Maps from --code-map values. 'seed' of a map is always the rollout seed of its calibration run (as in
    map_codes.py and rollout_eval.py); 'train_seed' is the training seed it was calibrated for (JSON only)."""
    maps = []
    for v in values or []:
        if v.lower().endswith('.json'):
            with open(v, encoding='utf-8') as f:
                for m in json.load(f)['maps']:
                    maps.append(dict(method=m.get('method'), seed=m.get('seed'), train_seed=m.get('train_seed'),
                                     agent_path=m.get('agent_path') or None, agent_sha1=m.get('agent_sha1') or '',
                                     mapping=m['mapping'],
                                     starts_hash=m.get('starts_hash'), source=v, vectors=m.get('vectors'),
                                     margin=m.get('margin'), stability=m.get('stability'),
                                     warnings=list(m.get('warnings') or [])))
            continue
        scope, _, body = v.rpartition(':') if '=' in v.split(':')[-1] and ':' in v else ('', '', v)
        method, seed = None, None
        if scope:
            method, _, s = scope.partition('@')
            seed = int(s) if s else None
        mapping = {}
        for part in body.split(','):
            name, _, style = part.partition('=')
            if style.strip() not in STYLES:
                raise SystemExit(f'--code-map {v!r}: style must be one of {STYLES}')
            mapping[name.strip()] = style.strip()
        maps.append(dict(method=method or None, seed=seed, train_seed=None, agent_path=None, agent_sha1='',
                         mapping=mapping, starts_hash=None, source='command line', vectors=None))
    return maps


def map_details(m):
    """Calibration details of a map_codes.py JSON map for the report notes ('' for a text map)."""
    if m['source'] == 'command line':
        return ''
    num = lambda x: f'{x:.2f}' if isinstance(x, (int, float)) else 'n/a'   # noqa: E731
    s = (f' (calibration rollout seed {m.get("seed")}, margin {num(m.get("margin"))}, bootstrap stability '
         f'{num(m.get("stability"))})')
    if m.get('warnings'):
        s += '; map_codes.py warnings: ' + '; '.join(map(str, m['warnings']))
    return s


def check_text_maps(maps, headers):
    """A text map applies to every file of its method (or to every file). Codes are arbitrary per trained policy,
    so refuse it when those files hold several training seeds or agents, and when its calibration seed (METHOD@SEED)
    is the rollout seed of a file it applies to (same start states = calibrated on the test run)."""
    for m in maps:
        if m['source'] != 'command line':
            continue
        hit = [h for h in headers if (m['method'] is None or h['method'] == m['method'])
               and set(m['mapping']) & set(h['unknown_names'])]
        agents = {(h['method'], h['train_seed'], agent_key(h), str(h['seed_index'])) for h in hit}
        if len(agents) > 1:
            raise SystemExit(f'--code-map {m["method"] or ""}...: this text map would apply to {len(agents)} '
                             f'conditioned agents / training seeds {sorted(agents)}; pass the map_codes.py JSON '
                             f'files instead (matched by agent and training seed)')
        same = [h['file'] for h in hit if m['seed'] is not None and h['seed'] == m['seed']]
        if same:
            raise SystemExit(f'--code-map {m["method"]}@{m["seed"]}: calibrated with rollout seed {m["seed"]}, the '
                             f'seed of {same}; the mapping must come from a run with another seed')


def agent_key(h):
    """Agent identity of a file header, for grouping files by agent (never written): rollout_io.known_sha1 (its
    agent_sha1; for an older file without one, the sha1 of the pkl at its absolute agent_path when that pkl is on this
    machine, so an older and a new recording of one pkl are one agent), else that agent_path, as before."""
    return rollout_io.known_sha1(h['agent_path'], h['agent_sha1']) or h['agent_path']


def file_header(path):
    """The small scalar fields of a rollout file, read without loading the arrays."""
    z = np.load(path, allow_pickle=False)
    get = lambda k, d: np.asarray(z[k]).reshape(-1)[0].item() if k in z.files else d   # noqa: E731
    seed = int(get('seed', 0))
    names = [str(x) for x in np.atleast_1d(z['cond_names'])] if 'cond_names' in z.files else []
    tgt = [str(x) for x in np.atleast_1d(z['target_style'])] if 'target_style' in z.files else ['unknown'] * len(names)
    idx = None                                        # which seed of a multi-seed pkl (rollout_eval.py meta_json)
    if 'meta_json' in z.files:
        try:
            idx = (json.loads(str(z['meta_json'])).get('agent') or {}).get('train_seed_index')
        except (ValueError, AttributeError):
            idx = None
    return dict(file=os.path.basename(path), method=str(get('method', os.path.splitext(os.path.basename(path))[0])),
                seed=seed, train_seed=int(get('train_seed', seed)), agent_path=str(get('agent_path', '')),
                agent_sha1=str(get('agent_sha1', '')), seed_index=idx,
                unknown_names=[n for n, t in zip(names, tgt) if t == 'unknown'])


def starts_hash(R):
    """Fingerprint of the episode start states (start_clip_k/start_frame_k when present)."""
    parts = [R.get('start_clip_k', R['start_clip']), R.get('start_frame_k', R['start_frame'])]
    a = np.concatenate([np.asarray(x).ravel() for x in parts]).astype(np.int64)
    if (a == -1).all():
        return None                                   # starts unknown: nothing to compare
    return f'{R["E"]}:' + hashlib.sha1(a.tobytes()).hexdigest()[:12]


def apply_code_maps(R, maps, notes):
    """Set target_style of 'unknown' conditions from the most specific matching map: by condition name, and, when the
    map has the calibration run's condition vectors (map_codes.py JSON), by vector. With vectors, a switch condition
    gets its target from the vectors before and after the switch step (a different producer label is overridden with a
    warning), and a constant-vector condition such as an alpha = 0 / 1 sweep end gets the style of its code.
    Agent identity (rollout_io.same_agent, with rollout_io.known_sha1 on both sides): the same agent_sha1 (for an older
    file or map without one, the sha1 of the pkl at its absolute agent_path when that pkl is on this machine), else
    the same absolute agent_path; a map of another agent is never used. When the files cannot tell (a hash on one side
    only, file names only), the map is matched by method and training seed, like a map without an agent, and the notes
    say so. Of equally fitting maps, the first one given with a non-empty mapping is used. When another equally
    fitting map of an agent labels this file's conditions otherwise: if both are of one agent (two calibrations), the
    first is used and the notes say so; if they fit by method and training seed only and are not known to be of one
    agent, the run stops instead of picking one. A fitting map that is not used keeps why in m['fits']."""
    own = rollout_io.known_sha1(R['agent_path'], R.get('agent_sha1'))
    fname = os.path.basename(R['path'])

    def ident(m):                                 # a map's agent_sha1, or the sha1 of its pkl if on this machine
        return rollout_io.known_sha1(m['agent_path'], m.get('agent_sha1'))

    def same(m):
        return rollout_io.same_agent(m['agent_path'], ident(m), R['agent_path'], own)

    def score(m):
        if m.get('train_seed') is not None and int(m['train_seed']) != int(R['train_seed']):
            return -1                               # calibrated for another training seed (codes are per policy)
        s = same(m)
        if s is not None:
            return 3 if s else -1
        if m['method'] is not None and m['method'] != R['method']:
            return -1
        return 1 + (m['method'] is not None) * 0.5 + (m.get('train_seed') is not None) * 0.25

    def label(m):
        """(targets, applied, warnings) that map m gives this file; R is not changed."""
        tgt, applied, warn = list(R['target_style']), {}, []
        for k, name in enumerate(R['cond_names']):
            if tgt[k] == 'unknown' and name in m['mapping']:
                tgt[k] = applied[name] = m['mapping'][name]
        vec = {n: np.asarray(v, float) for n, v in (m.get('vectors') or {}).items() if n in m['mapping'] and len(v)}
        if vec and all(len(v) == R['cond_dim'] for v in vec.values()):
            def style_of(x):
                hit = {m['mapping'][n] for n, v in vec.items() if np.allclose(x, v, atol=1e-5)}
                return hit.pop() if len(hit) == 1 else None
            for k, name in enumerate(R['cond_names']):
                sw, t_old = int(R['switch_step'][k]), tgt[k]
                if 0 < sw < R['T']:
                    a, b = style_of(R['cond'][k, sw - 1]), style_of(R['cond'][k, sw])
                    if a and b and a != b and t_old != f'{a}>{b}':
                        if t_old != 'unknown':
                            warn.append(f'WARNING {fname}: switch condition {name!r} was labelled {t_old!r}, but its '
                                        f'condition vectors map to {a}>{b} under the code map; {a}>{b} is used')
                        tgt[k] = applied[name] = f'{a}>{b}'
                elif t_old == 'unknown' and len(R['cond'][k]) and np.allclose(R['cond'][k], R['cond'][k, :1],
                                                                              atol=1e-6):
                    st = style_of(R['cond'][k, 0])
                    if st:
                        tgt[k] = applied[name] = st
        return tgt, applied, warn

    def cal(m):
        return f'{rollout_io.file_name(m["source"])} (calibration rollout seed {m.get("seed")})'
    cands = sorted([m for m in maps if score(m) >= 0], key=lambda m: (score(m), bool(m['mapping'])), reverse=True)
    if not cands:
        return None
    m = cands[0]
    fallback = bool(m['agent_path'] or m.get('agent_sha1')) and same(m) is None
    tgt, applied, warn = label(m)
    rivals, one = [], []
    if fallback or same(m):                       # another equally fitting map of an agent labels this file otherwise
        rivals = [c for c in cands[1:] if score(c) == score(m) and c['mapping']
                  and (c['agent_path'] or c.get('agent_sha1')) and label(c)[0] != tgt]
        one = [rollout_io.same_agent(m['agent_path'], ident(m), c['agent_path'], ident(c)) for c in rivals]
    if rivals and fallback and not all(one):      # maps not known to be of one agent disagree: never guess
        raise SystemExit(f'--code-map: {1 + len(rivals)} maps '
                         f'{"of different agents" if False in one else "not known to be of one agent"} fit {fname} '
                         f'({R["method"]} training seed {R["train_seed"]}) by method and training seed only and '
                         f'label its conditions differently, and the files cannot tell which agent recorded it '
                         f'(agent_sha1 is not on both sides): pass only the map of this agent, or record the file '
                         f'again with rollout_eval.py')
    for k, t in enumerate(tgt):
        R['target_style'][k] = t
    notes.extend(warn)
    for c in cands[1:]:                           # why a fitting map is not used (for the notes on unused maps)
        c.setdefault('fits', {}).setdefault(fname, 'its mapping is empty' if not c['mapping'] else
                                            'a better fitting map was used' if score(c) < score(m) else
                                            'an equally fitting map given before it was used')
    if not applied:
        m.setdefault('fits', {}).setdefault(fname, 'its mapping is empty' if not m['mapping'] else
                                            'none of its conditions is in the map')
    if applied:
        m['used'] = True
        if m.get('seed') is not None and int(m['seed']) == int(R['seed']):
            raise SystemExit(f'--code-map {os.path.basename(str(m["source"]))}: calibrated with rollout seed '
                             f'{m["seed"]}, the rollout seed of {fname}; the mapping must come '
                             f'from a calibration run with another seed')
        notes.append(f'{fname} ({R["method"]} training seed {R["train_seed"]}): code map '
                     f'{applied} from {rollout_io.file_name(m["source"])}' + map_details(m))
        if rivals:                                # two calibrations of one agent disagree: the first given is used
            notes.append(f'WARNING {fname}: {1 + len(rivals)} calibrations of one agent fit it and label its '
                         f'conditions differently ({", ".join(cal(c) for c in [m, *rivals])}); the first given, '
                         f'{cal(m)}, is used: compare their margins and stability, and pass one map')
        if fallback:
            ap = str(m['agent_path'] or '')       # a pkl path / name, or a label of a hand-made map
            ap = rollout_io.file_name(ap) if rollout_io.is_abs_path(ap) or ap.lower().endswith('.pkl') else ap
            notes.append(f'WARNING {fname}: the code map of agent {ap or "?"} from '
                         f'{rollout_io.file_name(m["source"])} was matched by method and training seed only (the '
                         f'files do not both carry agent_sha1); make sure it was calibrated on this checkpoint')
        if m.get('starts_hash') and m['starts_hash'] == starts_hash(R):  # None never matches
            notes.append(f'WARNING {fname}: the code map was calibrated on a run with the same '
                         f'start states as this test run; use a separate calibration run (another seed).')
    return applied


# ----------------------------------------------------------------------------------------------------------------
# per-episode analysis
# ----------------------------------------------------------------------------------------------------------------
def text_kind(text, target, templates, heldout=None):
    """'template' = a training template; 'heldout' = a frozen held-out paraphrase (any other text when no prompt
    file is used); 'other' = in neither list, left out of M6; '' = no text."""
    t = text.strip().lower()
    if not t:
        return ''
    if t in {x.strip().lower() for s in templates.values() for x in s}:
        return 'template'
    return 'heldout' if heldout is None or t in heldout else 'other'


def load_prompts(path, ref, notes):
    """Held-out paraphrases of the frozen prompt file (M6) and the style of every known text."""
    text_style = {x.strip().lower(): s for s, xs in ref['train_templates'].items() for x in xs}
    if not path or not os.path.exists(path):
        return None, text_style
    with open(path, encoding='utf-8') as f:
        P = json.load(f)
    norm = lambda d: {s: sorted(x.strip().lower() for x in xs) for s, xs in d.items()}
    if norm(P.get('train_templates', {})) != norm(ref['train_templates']):
        notes.append(f'{os.path.basename(path)}: train_templates differ from the reference; the reference ones '
                     f'define "template"')
    held = {h['text'].strip().lower(): s for s, hs in P.get('heldout_paraphrases', {}).items() for h in hs}
    text_style.update(held)
    return set(held), text_style


def is_base(target, alpha, switch_step, cond_dim):
    """Conditions used for the headline: no switch, not an interior interpolation point. M2 needs a known target
    (or an unconditioned policy, d = 0, which is scored as if commanded with each style)."""
    if target in rollout_io.SWITCH_TARGETS or switch_step >= 0:
        return False
    if np.isfinite(alpha) and not (alpha in (0.0, 1.0) and target in STYLES):
        return False
    return target in STYLES or target == 'unknown'


def fall_info(Q, absorbing, alive, cfg):
    """First invalid frame (fall) and its cause. Priority at the same frame:
    nonfinite > bad_quaternion > absorbing > tilt > alive. bad_quaternion = a finite root quaternion whose norm is
    outside 1 +- quat_norm_tol (MuJoCo keeps it at 1; e.g. all zeros from a broken writer), where neither the tilt
    nor the leg kinematics are defined."""
    T = len(Q)
    finite = np.isfinite(Q).all(1)
    with np.errstate(invalid='ignore'):
        qn = np.linalg.norm(Q[:, 3:7], axis=1)
    tilt = gm.pelvis_tilt_deg(Q)
    flags = dict(nonfinite=~finite, bad_quaternion=finite & (np.abs(qn - 1) > cfg['quat_norm_tol']),
                 absorbing=np.asarray(absorbing, bool),
                 tilt=np.nan_to_num(tilt, nan=0.0) > cfg['tilt_deg'], alive=~np.asarray(alive, bool))
    bad = np.zeros(T, bool)
    for f in flags.values():
        bad |= f
    if not bad.any():
        return T, 'none', tilt
    fs = int(bad.argmax())
    cause = next(c for c, f in flags.items() if f[fs])
    return fs, cause, tilt


def analyze_file(R, fi, G, cfg, templates, heldout=None):
    fps, T, E, K = R['fps'], R['T'], R['E'], R['K']
    w0, pre = int(round(cfg['warmup_s'] * fps)), int(round(cfg['prefall_s'] * fps))
    swin = int(round(cfg['switch_window_s'] * fps))
    thr = cfg['thr']
    rows, strides = [], []
    for k in range(K):
        target, sw, alpha = R['target_style'][k], int(R['switch_step'][k]), float(R['alpha'][k])
        text = R['text'][k]
        cinfo = dict(file=os.path.basename(R['path']), file_idx=fi, method=R['method'], seed=R['train_seed'],
                     rollout_seed=R['seed'], cond=R['cond_names'][k], k=k, target=target, text=text,
                     text_kind=text_kind(text, target, templates, heldout), alpha=alpha, interp_group=R['interp_group'][k],
                     switch_step=sw, cond_dim=R['cond_dim'], fps=fps,
                     base=is_base(target, alpha, sw, R['cond_dim']),
                     unconditioned=bool(R['cond_dim'] == 0 and target == 'unknown'))
        switch = target in rollout_io.SWITCH_TARGETS
        old, new = target.split('>') if switch else (None, None)
        for e in range(E):
            Q = np.asarray(R['qpos'][k, :, e], float)
            fs, cause, tilt = fall_info(Q, R['absorbing'][k, :, e], R['alive'][k, :, e], cfg)
            fell = fs < T
            first_dead = int(np.argmax(~R['alive'][k, :, e])) if (~R['alive'][k, :, e]).any() else T
            sc = int(R['start_clip_k'][k, e]) if 'start_clip_k' in R else int(R['start_clip'][e])
            sf = int(R['start_frame_k'][k, e]) if 'start_frame_k' in R else int(R['start_frame'][e])
            w1 = fs - pre if fell else T
            ep = dict(cinfo, episode=e, slot=f'{fi}:{e}', ep_uid=f'{fi}:{k}:{e}', start_clip=sc, start_frame=sf,
                      fall=bool(fell), fall_step=int(fs) if fell else -1, fall_cause=cause,
                      t_fall_s=fs / fps if fell else T / fps, horizon_s=T / fps,      # frame t is at t / fps
                      max_tilt_deg=float(np.nanmax(tilt[:fs])) if fs > 0 else np.nan,
                      nan_frames=int((~np.isfinite(Q[:first_dead]).all(1)).sum()),
                      win_start_s=w0 / fps, win_end_s=max(w1, w0) / fps)
            if fs >= 10:
                res = G.analyze(Q[:fs], fps)
                D = res.strides
                left_td = G.touchdowns(res.stance[:, 0])
                ep['distance_m'] = res.summary['distance_m']
                ep['net_displacement_m'] = res.summary['net_displacement_m']
            else:
                D = pd.DataFrame(columns=gm.STRIDE_COLUMNS + ['straight', 'stomp_score'])
                left_td = np.zeros(0, int)
                ep['distance_m'] = ep['net_displacement_m'] = 0.0
            D = D[(D['start_frame'] >= w0) & (D['end_frame'] < w1)].copy()
            n = len(D)
            side = (D['stomp_score'].to_numpy(float) > thr) if n else np.zeros(0, bool)
            ep.update(n_strides=n, walk_success=bool((not fell) and n >= cfg['min_strides']),
                      median_stomp=med(D['stomp_score']), frac_stomp=float(side.mean()) if n else np.nan)
            for a in ATTRS:
                ep['median_' + a] = med(D[a]) if n else np.nan
            ep['in_place'] = bool(ep['walk_success'] and ep['median_speed_m_s'] < cfg['in_place_speed'])
            if target in STYLES:
                corr = side if target == 'stomp' else ~side
                ep['n_correct'] = int(corr.sum())
                ok = ep['median_stomp'] > thr if target == 'stomp' else ep['median_stomp'] < thr
                ep['style_success'] = bool(ep['walk_success'] and n > 0 and ok)
            else:
                corr = np.full(n, np.nan)
                ep['n_correct'] = np.nan
                ep['style_success'] = np.nan
            phase = np.full(n, '', dtype=object)
            if switch:
                st, en = D['start_frame'].to_numpy(int), D['end_frame'].to_numpy(int)
                phase = np.where(en <= sw, 'pre', np.where(st >= sw, 'post', 'across')).astype(object)
                newside = side if new == 'stomp' else ~side
                oldside = side if old == 'stomp' else ~side
                corr = np.where(phase == 'pre', oldside, np.where(phase == 'post', newside, np.nan)).astype(float)
                is_pre, is_post = phase == 'pre', phase == 'post'
                # latency over every gait cycle (left touch-down to left touch-down) that starts after the switch,
                # inside the window: a cycle the stride rules reject (an irregular transition step) is not new-style
                new_of = {(a, b): bool(x) for a, b, x in zip(st.tolist(), en.tolist(), newside.tolist())}
                cyc = [(int(a), int(b)) for a, b in zip(left_td[:-1], left_td[1:]) if a >= max(sw, w0) and b < w1]
                okc = [new_of.get(c, False) for c in cyc]
                j = next((i for i in range(len(cyc) - 1) if okc[i] and okc[i + 1]), None)
                ep.update(pre_n=int(is_pre.sum()), pre_correct=int(oldside[is_pre].sum()), post_n=int(is_post.sum()),
                          post_correct=int(newside[is_post].sum()), post_cycles=len(cyc),
                          post_rejected_cycles=int(sum(c not in new_of for c in cyc)), switched=j is not None,
                          latency_strides=float(j) if j is not None else np.nan,
                          latency_s=float((cyc[j][0] - sw) / fps) if j is not None else np.nan)
                ep['fell_before_switch'] = bool(fs < sw)
                ep['no_fall_after_switch'] = bool(fs >= min(T, sw + swin))
                ep['switch_success'] = bool(ep['no_fall_after_switch'] and ep['switched'])
            rows.append(ep)
            if n:
                D.insert(0, 'ep_uid', ep['ep_uid'])
                for c in ('file_idx', 'method', 'seed', 'cond', 'k', 'target', 'alpha', 'episode', 'slot'):
                    D[c] = ep[c]
                D['phase'] = phase
                D['side_stomp'] = side
                D['correct'] = np.asarray(corr, float)
                strides.append(D)
    return rows, strides


# ----------------------------------------------------------------------------------------------------------------
# aggregation with the cluster bootstrap
# ----------------------------------------------------------------------------------------------------------------
class Ctx:
    """Reference data shared by all summaries."""

    def __init__(self, ref, expert_strides, cfg):
        self.ref, self.cfg, self.expert_strides = ref, cfg, expert_strides
        self.scaler = sm.Standardizer.from_dict(ref['style_feature_scaler'])
        self.Xref = {s: self.scaler(expert_strides[expert_strides['style'] == s]) for s in STYLES}
        stored = (ref.get('fd_noise_floor') or {}).get(str(cfg['fd_n']))
        if stored and all(s in stored for s in STYLES):   # one source of truth: the floors in expert_reference.json
            self.floor = {s: dict(stored[s]) for s in STYLES}
            self.floor_source = 'expert_reference.json'
        else:                                             # another --fd-n: draw the floor here
            rng = np.random.default_rng(cfg['seed'] + 1)
            self.floor = {s: sm.fd_noise_floor(self.Xref[s], cfg['fd_n'], 1000, rng) for s in STYLES}
            self.floor_source = 'evaluate.py'


def group_weights(E, B, seed):
    """Bootstrap counts over the episode slots of E (strata = training seed)."""
    slots = E[['slot', 'seed']].drop_duplicates('slot')
    W = sm.boot_weights(slots['seed'].to_numpy(), B, seed)
    return W, {s: i for i, s in enumerate(slots['slot'])}


def summarize(E, S, W, pos, ctx, target=None, with_fd=True):
    """Metrics of one set of episodes E (and their strides S) with bootstrap CIs.
    target: commanded style used for M2/M3 (default: the common target of E). Returns (values, boot arrays)."""
    cfg = ctx.cfg
    thr = cfg['thr']
    out, boots = {}, {}
    n = len(E)
    if target is None:
        ts = E['target'].unique().tolist()
        target = ts[0] if len(ts) == 1 else 'mixed'
    out['n_episodes'] = n
    if n == 0:
        return out, boots
    We = W[:, [pos[s] for s in E['slot']]]
    ep_pos = {u: i for i, u in enumerate(E['ep_uid'])}
    S = S[S['ep_uid'].isin(ep_pos)] if len(S) else S
    spos = S['ep_uid'].map(ep_pos).to_numpy(int) if len(S) else np.zeros(0, int)
    Ws = We[:, spos]
    # clusters (episode slots) that carry each kind of value; a CI over fewer than ci_min_clusters is n/a
    n_cl = int(E['slot'].nunique())
    n_cl_strides = int(E['slot'].iloc[np.unique(spos)].nunique()) if len(spos) else 0
    n_cl_ems = int(E.loc[np.isfinite(E['median_stomp'].to_numpy(float)), 'slot'].nunique())
    out['n_slots'], out['n_slots_with_strides'] = n_cl, n_cl_strides

    def put(name, value, boot, n_clusters):
        out[name] = value
        boot = np.asarray(boot, float)
        if n_clusters < cfg['ci_min_clusters']:
            boot = np.full(boot.shape, np.nan)        # combinations (balanced accuracy, M7 curves) become n/a too
        boots[name] = boot
        out[name + '_lo'], out[name + '_hi'] = ci_c(boot, n_clusters, cfg)

    # M1
    fall = E['fall'].to_numpy(float)
    put('fall_rate', float(fall.mean()), sm.weighted_mean(fall, We), n_cl)
    tf = E['t_fall_s'].to_numpy(float)          # a non-fall is censored at its own file's horizon
    fb = E['fall'].to_numpy(bool)
    km, km_censored = sm.km_median(tf, fb)      # Kaplan-Meier median (= lower median when all share one horizon)
    put('time_to_fall_median_s', km, sm.km_median(tf, fb, We)[0], n_cl)
    out['time_to_fall_censored'] = bool(km_censored)
    out['horizon_s'] = float(E['horizon_s'].max())
    put('distance_m', med(E['distance_m']), sm.weighted_median(E['distance_m'].to_numpy(float), We), n_cl)
    walk = E['walk_success'].to_numpy(float)
    put('walk_success_rate', float(walk.mean()), sm.weighted_mean(walk, We), n_cl)
    out['strides_per_episode'] = float(E['n_strides'].mean())
    out['in_place_rate'] = float(E['in_place'].mean())
    out['nonfinite_episode_rate'] = float((E['fall_cause'] == 'nonfinite').mean())
    causes = E.loc[E['fall'], 'fall_cause'].value_counts()
    out['fall_causes'] = ' '.join(f'{c}:{v}' for c, v in causes.items())
    # M2
    out['n_strides'] = int(len(S))
    st = S['stomp_score'].to_numpy(float) if len(S) else np.zeros(0)
    side = st > thr
    n_ep = np.bincount(spos, minlength=n).astype(float)
    put('median_stomp', med(st), sm.weighted_median(st, Ws), n_cl_strides)
    put('episode_median_stomp', med(E['median_stomp']), sm.weighted_median(E['median_stomp'].to_numpy(float), We),
        n_cl_ems)
    put('frac_strides_stomp', float(side.mean()) if len(st) else np.nan,
        sm.weighted_ratio(np.bincount(spos, weights=side.astype(float), minlength=n), n_ep, We), n_cl_strides)
    out['target_used'] = target
    if target in STYLES:
        corr = side if target == 'stomp' else ~side
        put('stride_acc', float(corr.mean()) if len(st) else np.nan,
            sm.weighted_ratio(np.bincount(spos, weights=corr.astype(float), minlength=n), n_ep, We), n_cl_strides)
        ems = E['median_stomp'].to_numpy(float)
        ok = (ems > thr) if target == 'stomp' else (ems < thr)
        succ = (E['walk_success'].to_numpy(bool) & ok).astype(float)
        put('style_success_rate', float(succ.mean()), sm.weighted_mean(succ, We), n_cl)
    # M3
    X = ctx.scaler(S[sm.STYLE_FEATURES]) if len(S) else np.zeros((0, len(sm.STYLE_FEATURES)))
    rng = np.random.default_rng(cfg['seed'] + 7)
    out['fd_n'] = cfg['fd_n']
    if with_fd:
        for s in STYLES:
            out['fd_vs_' + s] = sm.fd_subsampled(X, ctx.Xref[s], cfg['fd_n'], cfg['fd_reps'], rng)
        if target in STYLES:
            # the CI repeats the whole estimate in each replicate: median over fd_boot_draws draws of nfd distinct
            # strides of the resampled episodes (a stride weighted by how often its episode was drawn, never used
            # twice in one draw, as in the estimate itself) vs nfd random expert strides
            nb = min(cfg['boot_fd'], len(Ws))            # fewer replicates when --boot is below boot_fd
            fd_boot = np.full(nb, np.nan)
            nfd, nd = cfg['fd_n'], cfg['fd_boot_draws']
            Xr = ctx.Xref[target]
            okX = np.isfinite(X).all(1) if len(X) else np.zeros(0, bool)
            for b in range(nb):
                cnt = Ws[b] * okX
                u = np.flatnonzero(cnt > 0)
                if len(u) < nfd or len(Xr) < nfd:
                    continue
                keys = np.log(rng.random((nd, len(u)))) / cnt[u]          # Efraimidis-Spirakis weighted keys
                I = u[np.argpartition(-keys, nfd - 1, axis=1)[:, :nfd]]
                J = np.argpartition(rng.random((nd, len(Xr))), nfd - 1, axis=1)[:, :nfd]
                fd_boot[b] = float(np.median(sm.frechet_distance_batch(X[I], Xr[J])))
            put('fd_commanded', out['fd_vs_' + target], fd_boot, n_cl_strides)
            out['fd_floor_median'] = ctx.floor[target]['median']
            out['fd_floor_p95'] = ctx.floor[target]['p95']
    # M4 / M5
    for a in ATTRS:
        v = S[a].to_numpy(float) if len(S) else np.zeros(0)
        put(a, med(v), sm.weighted_median(v, Ws), n_cl_strides)
        if target in STYLES:
            out['expert_' + a] = ctx.ref['feature_medians'][target].get(a, np.nan)
    return out, boots


def seed_stats(per_seed, keys, metrics):
    """Mean and SD over seeds of the per-seed point values; <metric>_seed_n = number of seeds with a value (a seed
    without strides has no stride metrics, and the mean / SD then rest on fewer seeds than n_seeds)."""
    rows = []
    for key, g in per_seed.groupby(keys, sort=False):
        r = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        r['n_seeds'] = int(g['seed'].nunique())
        for m in metrics:
            if m in g:
                v = pd.to_numeric(g[m], errors='coerce').to_numpy(float)
                v = v[np.isfinite(v)]
                r[m + '_seed_mean'] = float(v.mean()) if len(v) else np.nan
                r[m + '_seed_sd'] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
                r[m + '_seed_n'] = int(len(v))
        rows.append(r)
    return pd.DataFrame(rows)


POINT_METRICS = ['fall_rate', 'time_to_fall_median_s', 'distance_m', 'walk_success_rate', 'stride_acc',
                 'median_stomp', 'episode_median_stomp', 'frac_strides_stomp', 'style_success_rate',
                 'fd_commanded', 'fd_vs_neutral', 'fd_vs_stomp'] + ATTRS


def per_condition(EP, ST, ctx):
    """summary.csv (per method, seed, condition) and summary_pooled.csv (per method, condition)."""
    cfg = ctx.cfg
    cond_cols = ['target', 'text', 'text_kind', 'alpha', 'interp_group', 'switch_step', 'cond_dim', 'base',
                 'unconditioned']
    rows = []
    for (method, seed), Eg in EP.groupby(['method', 'seed'], sort=False):
        W, pos = group_weights(Eg, cfg['boot'], cfg['seed'])
        Sg = ST[(ST['method'] == method) & (ST['seed'] == seed)] if len(ST) else ST
        for cond, Ec in Eg.groupby('cond', sort=False):
            is_sw = Ec['target'].iloc[0] in rollout_io.SWITCH_TARGETS
            v, _ = summarize(Ec, Sg, W, pos, ctx, with_fd=not is_sw)
            rows.append(dict(method=method, seed=seed, cond=cond, **Ec.iloc[0][cond_cols].to_dict(), **v))
    summary = pd.DataFrame(rows)
    prow = []
    for method, Em in EP.groupby('method', sort=False):
        W, pos = group_weights(Em, cfg['boot'], cfg['seed'])
        Sm = ST[ST['method'] == method] if len(ST) else ST
        for cond, Ec in Em.groupby('cond', sort=False):
            is_sw = Ec['target'].iloc[0] in rollout_io.SWITCH_TARGETS
            v, _ = summarize(Ec, Sm, W, pos, ctx, with_fd=not is_sw)
            prow.append(dict(method=method, cond=cond, n_seeds=int(Ec['seed'].nunique()),
                             **Ec.iloc[0][cond_cols].to_dict(), **v))
    pooled = pd.DataFrame(prow)
    sd = seed_stats(summary, ['method', 'cond'], POINT_METRICS)
    pooled = pooled.merge(sd.drop(columns='n_seeds'), on=['method', 'cond'], how='left')
    return summary, pooled


def by_target_and_methods(EP, ST, ctx):
    """by_target.csv and methods.csv: per (method, seed) and pooled over seeds."""
    cfg = ctx.cfg
    bt_rows, m_rows = [], []
    groups = [((m, s), g) for (m, s), g in EP.groupby(['method', 'seed'], sort=False)]
    groups += [((m, 'pooled'), g) for m, g in EP.groupby('method', sort=False)]
    for (method, seed), Eg in groups:
        W, pos = group_weights(Eg, cfg['boot'], cfg['seed'])
        Sg = ST[(ST['method'] == method) & ((ST['seed'] == seed) if seed != 'pooled' else True)] if len(ST) else ST
        base = Eg[Eg['base']]
        uncond = bool(len(base)) and bool(base['unconditioned'].all())
        row = dict(method=method, seed=seed, n_seeds=int(Eg['seed'].nunique()),
                   n_base_conditions=int(base['cond'].nunique()), n_base_episodes=int(len(base)),
                   unconditioned=uncond)
        v, b = summarize(base, Sg, W, pos, ctx, target='all', with_fd=False)
        for m in ('fall_rate', 'time_to_fall_median_s', 'distance_m', 'walk_success_rate'):
            for suf in ('', '_lo', '_hi'):
                row[m + suf] = v.get(m + suf, np.nan)
        row['time_to_fall_censored'] = v.get('time_to_fall_censored', np.nan)
        row['in_place_rate'] = v.get('in_place_rate', np.nan)
        tb = {}
        for t in STYLES:
            Et = base if uncond else base[base['target'] == t]
            vt, bt = summarize(Et, Sg, W, pos, ctx, target=t)
            tb[t] = (vt, bt)
            bt_rows.append(dict(method=method, seed=seed, target=t, n_conditions=int(Et['cond'].nunique()),
                                as_if_commanded=uncond, **vt))
        for m, out_name in (('stride_acc', 'balanced_stride_acc'), ('style_success_rate', 'style_success')):
            if all(m in tb[t][0] for t in STYLES):
                row[out_name] = 0.5 * (tb['neutral'][0][m] + tb['stomp'][0][m])
                lo, hi = sm.ci(0.5 * (tb['neutral'][1][m] + tb['stomp'][1][m]))
                row[out_name + '_lo'], row[out_name + '_hi'] = lo, hi
            else:
                row[out_name] = row[out_name + '_lo'] = row[out_name + '_hi'] = np.nan
        for t in STYLES:
            row['success_' + t] = tb[t][0].get('style_success_rate', np.nan)
            row['stride_acc_' + t] = tb[t][0].get('stride_acc', np.nan)
            row['median_stomp_' + t] = tb[t][0].get('median_stomp', np.nan)
            row['fd_' + t] = tb[t][0].get('fd_commanded', np.nan)
            row['fd_' + t + '_lo'] = tb[t][0].get('fd_commanded_lo', np.nan)
            row['fd_' + t + '_hi'] = tb[t][0].get('fd_commanded_hi', np.nan)
            row['fd_floor_' + t] = ctx.floor[t]['median']
            row['fd_floor_p95_' + t] = ctx.floor[t]['p95']
        # M5 classifier: speed + turn rate between commanded styles, folds by episode slot
        Sb = Sg[Sg['ep_uid'].isin(base['ep_uid']) & Sg['target'].isin(STYLES)] if len(Sg) else Sg
        if len(Sb) and not uncond:
            row['nuisance_bacc'] = sm.grouped_cv_balanced_acc(Sb[sm.NUISANCE_FEATURES], Sb['target'] == 'stomp',
                                                              Sb['slot'].astype(str) + '|' + Sb['seed'].astype(str))
        else:
            row['nuisance_bacc'] = np.nan
        # M6 language: balanced accuracy / success over training templates and held-out paraphrases
        for kind in ('template', 'heldout'):
            Ek = base[base['text_kind'] == kind]
            res = {t: summarize(Ek[Ek['target'] == t], Sg, W, pos, ctx, target=t, with_fd=False) for t in STYLES}
            for m, out_name in (('stride_acc', f'{kind}_balanced_stride_acc'),
                                ('style_success_rate', f'{kind}_style_success')):
                if all(m in res[t][0] for t in STYLES):
                    row[out_name] = 0.5 * (res['neutral'][0][m] + res['stomp'][0][m])
                    row[out_name + '_lo'], row[out_name + '_hi'] = sm.ci(0.5 * (res['neutral'][1][m] +
                                                                                 res['stomp'][1][m]))
                else:
                    row[out_name] = row[out_name + '_lo'] = row[out_name + '_hi'] = np.nan
            row[f'{kind}_n_texts'] = int(Ek['text'].nunique())
        m_rows.append(row)
    bt = pd.DataFrame(bt_rows)
    mt = pd.DataFrame(m_rows)
    per_seed = mt[mt['seed'] != 'pooled']
    if len(per_seed):
        sd = seed_stats(per_seed, ['method'], ['fall_rate', 'walk_success_rate', 'balanced_stride_acc',
                                               'style_success', 'fd_neutral', 'fd_stomp', 'nuisance_bacc',
                                               'template_balanced_stride_acc', 'heldout_balanced_stride_acc'])
        mt = mt.merge(sd.drop(columns='n_seeds'), on='method', how='left')
        mt.loc[mt['seed'] != 'pooled', [c for c in mt.columns if c.endswith(('_seed_mean', '_seed_sd', '_seed_n'))]] \
            = np.nan
    return bt, mt


def interpolation(EP, ST, ctx):
    cfg = ctx.cfg
    E = EP[np.isfinite(EP['alpha'].to_numpy(float))].copy()
    if not len(E):
        return pd.DataFrame(), pd.DataFrame()
    E['alpha_r'] = E['alpha'].round(4)
    rows, curves = [], []
    groups = [((m, s, g), d) for (m, s, g), d in E.groupby(['method', 'seed', 'interp_group'], sort=False)]
    groups += [((m, 'pooled', g), d) for (m, g), d in E.groupby(['method', 'interp_group'], sort=False)]
    for (method, seed, grp), Eg in groups:
        W, pos = group_weights(Eg, cfg['boot'], cfg['seed'])
        Sg = ST[ST['ep_uid'].isin(Eg['ep_uid'])] if len(ST) else ST
        alphas, meds, mboot = [], [], []
        for a, Ea in Eg.groupby('alpha_r', sort=True):
            v, b = summarize(Ea, Sg, W, pos, ctx, target='unknown', with_fd=False)
            r = dict(method=method, seed=seed, interp_group=grp, alpha=a, n_conditions=int(Ea['cond'].nunique()))
            for m in ['n_episodes', 'fall_rate', 'fall_rate_lo', 'fall_rate_hi', 'walk_success_rate', 'n_strides',
                      'median_stomp', 'median_stomp_lo', 'median_stomp_hi', 'episode_median_stomp',
                      'frac_strides_stomp'] + [x for a_ in ATTRS for x in (a_, a_ + '_lo', a_ + '_hi')]:
                r[m] = v.get(m, np.nan)
            rows.append(r)
            alphas.append(a); meds.append(v.get('median_stomp', np.nan))
            mboot.append(b.get('median_stomp', np.full(cfg['boot'], np.nan)))
        ems = Eg.groupby('ep_uid').first()
        ends = [Eg.loc[np.isclose(Eg['alpha'].astype(float), a_), 'target'] for a_ in (0.0, 1.0)]
        ends = [e.iloc[0] if len(e) and e.nunique() == 1 and e.iloc[0] in STYLES else 'unknown' for e in ends]
        sgn = {('neutral', 'stomp'): 1.0, ('stomp', 'neutral'): -1.0}.get(tuple(ends), 1.0)
        meds = [sgn * x for x in meds]            # oriented: + = toward the alpha = 1 end style
        c = sm.interpolation_curve_stats(alphas, meds, ems['alpha'], sgn * ems['median_stomp'])
        c['endpoints'] = '>'.join(ends)
        c['oriented'] = sgn < 0
        mb = sgn * np.array(mboot)                # (n_alpha, B): paired replicates across alphas
        pt = np.isfinite(np.asarray(meds, float))  # alphas with strides in the point value
        rho_b, jr_b = [], []
        for bcol in mb.T:
            if (pt & ~np.isfinite(bcol)).any():   # a replicate uses the same alphas as the point value: an alpha
                rho_b.append(np.nan)              # whose strides come from < ci_min_clusters episode slots has no
                jr_b.append(np.nan)               # replicates, so both CIs become n/a
                continue
            s = sm.interpolation_curve_stats(alphas, bcol)
            rho_b.append(s['spearman_medians']); jr_b.append(s['jump_ratio'])
        c['spearman_medians_lo'], c['spearman_medians_hi'] = sm.ci(rho_b)
        c['jump_ratio_lo'], c['jump_ratio_hi'] = sm.ci(jr_b)
        fr = [r['fall_rate'] for r in rows[-len(alphas):]]
        curves.append(dict(method=method, seed=seed, interp_group=grp, fall_rate_min=float(np.nanmin(fr)),
                           fall_rate_max=float(np.nanmax(fr)), **c))
    return pd.DataFrame(rows), pd.DataFrame(curves)


def switching(EP, ST, ctx):
    cfg = ctx.cfg
    E = EP[EP['target'].isin(rollout_io.SWITCH_TARGETS)]
    if not len(E):
        return pd.DataFrame()
    rows = []
    groups = [((m, s), g) for (m, s), g in E.groupby(['method', 'seed'], sort=False)]
    groups += [((m, 'pooled'), g) for m, g in E.groupby('method', sort=False)]
    for (method, seed), Eg in groups:
        W, pos = group_weights(Eg, cfg['boot'], cfg['seed'])
        for cond, Ec in Eg.groupby('cond', sort=False):
            We = W[:, [pos[s] for s in Ec['slot']]]
            r = dict(method=method, seed=seed, cond=cond, target=Ec['target'].iloc[0],
                     switch_step=int(Ec['switch_step'].iloc[0]),
                     switch_s=float(Ec['switch_step'].iloc[0] / Ec['fps'].iloc[0]), n_episodes=len(Ec))
            ncl = lambda mask: int(Ec.loc[np.asarray(mask, bool), 'slot'].nunique())   # noqa: E731
            for m in ('fell_before_switch', 'no_fall_after_switch', 'switched', 'switch_success'):
                x = Ec[m].to_numpy(float)
                r[m + '_rate'] = float(x.mean())
                r[m + '_rate_lo'], r[m + '_rate_hi'] = ci_c(sm.weighted_mean(x, We), ncl(np.ones(len(Ec))), cfg)
            for m in ('latency_s', 'latency_strides'):
                x = Ec[m].to_numpy(float)
                r[m + '_median'] = med(x)
                r[m + '_median_lo'], r[m + '_median_hi'] = ci_c(sm.weighted_median(x, We), ncl(np.isfinite(x)), cfg)
            for ph in ('pre', 'post'):
                r[ph + '_acc'] = float(Ec[ph + '_correct'].sum() / Ec[ph + '_n'].sum()) if Ec[ph + '_n'].sum() else np.nan
                r[ph + '_acc_lo'], r[ph + '_acc_hi'] = ci_c(sm.weighted_ratio(Ec[ph + '_correct'].to_numpy(float),
                                                                              Ec[ph + '_n'].to_numpy(float), We),
                                                            ncl(Ec[ph + '_n'].to_numpy(float) > 0), cfg)
            r['post_cycles'] = int(Ec['post_cycles'].sum())
            r['post_rejected_cycles'] = int(Ec['post_rejected_cycles'].sum())
            rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------------------------------
def f_ci(v, lo=None, hi=None, d=2, pct=False):
    """'value [lo, hi]'; 'value [CI n/a]' when a CI was asked for but is undefined (too few episode slots or too
    many undefined replicates); 'n/a' when there is no value."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return 'n/a'
    k = 100 if pct else 1
    s = f'{k * v:.{0 if pct else d}f}'
    if lo is not None and hi is not None:
        if np.isfinite(lo) and np.isfinite(hi):
            s += f' [{k * lo:.{0 if pct else d}f}, {k * hi:.{0 if pct else d}f}]'
        else:
            s += ' [CI n/a]'
    return s + ('%' if pct else '')


def g(row, key, default=np.nan):
    v = row.get(key, default) if isinstance(row, dict) else (row[key] if key in row else default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def gi(row, key):
    v = g(row, key, 0.0)
    return int(v) if np.isfinite(v) else 0


def write_report(path, files_info, notes, EP, mt, bt, interp_c, sw, ctx):
    ref, cfg = ctx.ref, ctx.cfg
    L = ['# Evaluation report', '']
    L.append(f'Analysis window: drop the first {cfg["warmup_s"]:g} s and the {cfg["prefall_s"]:g} s before a fall; '
             f'fall = first of non-finite qpos, a root quaternion with norm outside 1 +- {cfg["quat_norm_tol"]:g}, '
             f'absorbing, alive False, pelvis tilt > {cfg["tilt_deg"]:g} deg; '
             f'walking success = no fall and '
             f'>= {cfg["min_strides"]} strides; stomp threshold {cfg["thr"]:g}. Values: pooled over seeds, '
             f'[95% cluster-bootstrap CI over episodes, B = {cfg["boot"]}]; "seeds" = mean +- SD over training seeds. '
             f'CI n/a: fewer than {cfg["ci_min_clusters"]} episode slots carry the value, or more than '
             f'{100 * (1 - cfg["ci_min_share"]):.0f}% of the bootstrap replicates leave it undefined. Median time to '
             f'fall = the time by which half of the episodes have fallen (Kaplan-Meier median, a non-fall censored at '
             f'its horizon); ">= horizon" when fewer than half fall. Pooled CIs are stratified by training seed: they '
             f'show the variation between episodes; "seeds" (mean +- SD) shows the variation between seeds.')
    L.append('')
    L.append('Inputs:')
    for f in files_info:
        L.append(f'- `{f["file"]}`: {f["method"]} training seed {f["seed"]} (rollout seed {f["rollout_seed"]}), '
                 f'K={f["K"]} conditions, E={f["E"]} episodes, {f["T"] / f["fps"]:g} s at {f["fps"]:g} Hz')
    L.append('')
    pooled = mt[mt['seed'] == 'pooled']
    L.append('## Headline (commanded conditions)')
    L.append('')
    L.append('| method | seeds | episodes | fall rate | median time to fall (s) | walking success | balanced stride '
             'accuracy | commanded-style success | FD to Neutral | FD to March | speed+turn classifier |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in pooled.iterrows():
        def sd(m):
            mu, s, k, n = g(r, m + '_seed_mean'), g(r, m + '_seed_sd'), g(r, m + '_seed_n'), g(r, 'n_seeds')
            if not (np.isfinite(n) and n > 1 and np.isfinite(k)):
                return ''
            if k < n:                     # some seeds have no value (e.g. no strides): say on how many it rests
                return f' ({k:.0f} of {n:.0f} seeds' + (f': {mu:.2f} +- {s:.2f})' if np.isfinite(s) else ')')
            return f' (seeds {mu:.2f} +- {s:.2f})' if np.isfinite(s) else ''
        tf = f_ci(g(r, 'time_to_fall_median_s'), g(r, 'time_to_fall_median_s_lo'), g(r, 'time_to_fall_median_s_hi'), 1)
        cen = r.get('time_to_fall_censored')
        if isinstance(cen, (bool, np.bool_)) and cen:
            tf = f'>= {g(r, "time_to_fall_median_s"):.0f} (censored)'
        L.append(f'| {r["method"]}{" (as if commanded)" if r["unconditioned"] else ""} | {r["n_seeds"]} | '
                 f'{r["n_base_episodes"]} | '
                 f'{f_ci(g(r, "fall_rate"), g(r, "fall_rate_lo"), g(r, "fall_rate_hi"))}{sd("fall_rate")} | {tf} | '
                 f'{f_ci(g(r, "walk_success_rate"), g(r, "walk_success_rate_lo"), g(r, "walk_success_rate_hi"))}'
                 f'{sd("walk_success_rate")} | '
                 f'{f_ci(g(r, "balanced_stride_acc"), g(r, "balanced_stride_acc_lo"), g(r, "balanced_stride_acc_hi"))}'
                 f'{sd("balanced_stride_acc")} | '
                 f'{f_ci(g(r, "style_success"), g(r, "style_success_lo"), g(r, "style_success_hi"))}'
                 f'{sd("style_success")} | '
                 f'{f_ci(g(r, "fd_neutral"), g(r, "fd_neutral_lo"), g(r, "fd_neutral_hi"), 2)}{sd("fd_neutral")} | '
                 f'{f_ci(g(r, "fd_stomp"), g(r, "fd_stomp_lo"), g(r, "fd_stomp_hi"), 2)}{sd("fd_stomp")} | '
                 f'{f_ci(g(r, "nuisance_bacc"))}{sd("nuisance_bacc")} |')
    fl = ctx.floor
    L.append(f'| expert reference (whole clips) | | {ref["n_strides"]["neutral"]}+{ref["n_strides"]["stomp"]} strides '
             f'| 0 | | | {ref["oracle"]["balanced_stride_acc"]:.2f} | | floor {fl["neutral"]["median"]:.2f} '
             f'(p95 {fl["neutral"]["p95"]:.2f}) | floor {fl["stomp"]["median"]:.2f} (p95 {fl["stomp"]["p95"]:.2f}) '
             f'| {ref["oracle"]["nuisance_speed_turn_cv_balanced_acc"]:.2f} |')
    L.append('')
    L.append(f'FD = Frechet distance on the 9 standardized stride features between {cfg["fd_n"]} random rollout '
             f'strides and {cfg["fd_n"]} random expert strides of the commanded style (median of {cfg["fd_reps"]} '
             f'draws); the floor is the same quantity between two disjoint expert subsets (from '
             f'{ctx.floor_source}). Compare FD with the floor first: its CI repeats the estimate (median of '
             f'{cfg["fd_boot_draws"]} draws) on resampled episodes and is conservative (wider than the spread of the '
             f'point value over repeated rollouts). The speed+turn classifier (speed, turn rate, signed turn rate) '
             f'should be near 0.5: higher means the commanded styles also differ in speed or turning direction.')
    L.append('')
    L.append('## Per commanded style (M2, M4, M5)')
    L.append('')
    hdr = ['method', 'style', 'episodes', 'strides', 'median stomp', 'stride accuracy', 'success'] + \
          [ATTR_LABEL[a] for a in ATTRS]
    L.append('| ' + ' | '.join(hdr) + ' |')
    L.append('|' + '---|' * len(hdr))
    for t in STYLES:
        em = ref['feature_medians'][t]
        L.append(f'| **expert** | {t} | | {ref["n_strides"][t]} | {em["stomp_score"]:.2f} | 1.00 | | ' +
                 ' | '.join(f'{em.get(a, np.nan):.2f}' if a in ('touchdown_speed_m_s', 'speed_m_s')
                            else f'{em.get(a, np.nan):.1f}' for a in ATTRS) + ' |')
    for _, r in bt[bt['seed'] == 'pooled'].iterrows():
        if not r['as_if_commanded'] and not g(r, 'n_episodes') > 0:
            continue                                  # no condition with this target (e.g. unmapped codes): see Notes
        cells = []
        for a in ATTRS:
            dd = 2 if a in ('touchdown_speed_m_s', 'speed_m_s') else 1
            cells.append(f_ci(g(r, a), g(r, a + '_lo'), g(r, a + '_hi'), dd))
        L.append(f'| {r["method"]} | {r["target"]}{" (as if)" if r["as_if_commanded"] else ""} | '
                 f'{gi(r, "n_episodes")} | {gi(r, "n_strides")} | '
                 f'{f_ci(g(r, "median_stomp"), g(r, "median_stomp_lo"), g(r, "median_stomp_hi"))} | '
                 f'{f_ci(g(r, "stride_acc"), g(r, "stride_acc_lo"), g(r, "stride_acc_hi"))} | '
                 f'{f_ci(g(r, "style_success_rate"), g(r, "style_success_rate_lo"), g(r, "style_success_rate_hi"))} | '
                 + ' | '.join(cells) + ' |')
    L.append('')
    if pooled[['template_n_texts', 'heldout_n_texts']].to_numpy(float).sum() > 0:
        L.append('## Language (M6): balanced over the two styles, chance = 0.50')
        L.append('')
        L.append('| method | training templates: texts | stride accuracy | success | held-out paraphrases: texts | '
                 'stride accuracy | success |')
        L.append('|---|---|---|---|---|---|---|')
        for _, r in pooled.iterrows():
            if r['template_n_texts'] + r['heldout_n_texts'] == 0:
                continue
            L.append(f'| {r["method"]} | {r["template_n_texts"]} | '
                     f'{f_ci(g(r, "template_balanced_stride_acc"), g(r, "template_balanced_stride_acc_lo"), g(r, "template_balanced_stride_acc_hi"))} | '
                     f'{f_ci(g(r, "template_style_success"), g(r, "template_style_success_lo"), g(r, "template_style_success_hi"))} | '
                     f'{r["heldout_n_texts"]} | '
                     f'{f_ci(g(r, "heldout_balanced_stride_acc"), g(r, "heldout_balanced_stride_acc_lo"), g(r, "heldout_balanced_stride_acc_hi"))} | '
                     f'{f_ci(g(r, "heldout_style_success"), g(r, "heldout_style_success_lo"), g(r, "heldout_style_success_hi"))} |')
        L.append('')
    if len(interp_c):
        L.append('## Interpolation (M7)')
        L.append('')
        L.append('| method | seed | sweep | ends (alpha 0 > 1) | alphas with strides | Spearman rho (medians) | '
                 'rho (episodes) | span | largest jump / span | fall rate min-max |')
        L.append('|---|---|---|---|---|---|---|---|---|---|')
        for _, r in interp_c.iterrows():
            L.append(f'| {r["method"]} | {r["seed"]} | {r["interp_group"]} | {r["endpoints"]} | '
                     f'{gi(r, "n_alpha_with_strides")} of {gi(r, "n_alpha")} | '
                     f'{f_ci(g(r, "spearman_medians"), g(r, "spearman_medians_lo"), g(r, "spearman_medians_hi"))} | '
                     f'{f_ci(g(r, "spearman_episodes"))} | {f_ci(g(r, "span"))} | '
                     f'{f_ci(g(r, "jump_ratio"), g(r, "jump_ratio_lo"), g(r, "jump_ratio_hi"))} | '
                     f'{g(r, "fall_rate_min"):.2f}-{g(r, "fall_rate_max"):.2f} |')
        L.append('')
        L.append('rho and span use the median stomp_score per alpha, sign-flipped when the alpha = 0 end is March, so '
                 '+1 / a positive span always mean a move toward the alpha = 1 style (ends unknown: as measured). '
                 'Largest jump / span: 0.1 for an even ramp over 11 alphas, 1.0 for a single step; n/a when the '
                 'span is below 0.1 (the command has almost no effect). An alpha without strides (all its episodes '
                 'fall early) makes the span n/a if it is an end, and the largest jump n/a anywhere (a gap would merge '
                 'two steps); rho then uses the alphas with strides. The CIs of rho and of the largest jump are n/a '
                 f'when an alpha has strides from fewer than {cfg["ci_min_clusters"]} episodes.')
        L.append('')
    if len(sw):
        L.append(f'## Switching (M8): command changes at the switch step')
        L.append('')
        L.append(f'| method | seed | condition | episodes | fell before the switch | no fall within '
                 f'{cfg["switch_window_s"]:g} s after | switched | switch success | latency (s) | latency (cycles) | '
                 'rejected cycles after the switch | accuracy before | accuracy after |')
        L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for _, r in sw.iterrows():
            L.append(f'| {r["method"]} | {r["seed"]} | {r["cond"]} ({r["target"]}) | {r["n_episodes"]} | '
                     f'{f_ci(g(r, "fell_before_switch_rate"))} | '
                     f'{f_ci(g(r, "no_fall_after_switch_rate"), g(r, "no_fall_after_switch_rate_lo"), g(r, "no_fall_after_switch_rate_hi"))} | '
                     f'{f_ci(g(r, "switched_rate"), g(r, "switched_rate_lo"), g(r, "switched_rate_hi"))} | '
                     f'{f_ci(g(r, "switch_success_rate"), g(r, "switch_success_rate_lo"), g(r, "switch_success_rate_hi"))} | '
                     f'{f_ci(g(r, "latency_s_median"), g(r, "latency_s_median_lo"), g(r, "latency_s_median_hi"), 1)} | '
                     f'{f_ci(g(r, "latency_strides_median"), g(r, "latency_strides_median_lo"), g(r, "latency_strides_median_hi"), 1)} | '
                     f'{gi(r, "post_rejected_cycles")} of {gi(r, "post_cycles")} | '
                     f'{f_ci(g(r, "pre_acc"))} | {f_ci(g(r, "post_acc"))} |')
        L.append('')
        L.append('Rates are over all episodes: an episode that fell before the switch counts as not switched. Switch '
                 'success = switched and no fall within the window after the switch. Switched = two consecutive gait '
                 'cycles (left touch-down to left touch-down) after the switch are strides on the new side of 0.5; a '
                 'cycle that the stride rules reject (an irregular transition step) counts as not switched. Latency = '
                 'time from the switch to the first of those two cycles (median over switched episodes), and the '
                 'number of post-switch cycles before it (0 = the first two cycles after the switch are already in '
                 'the new style). A policy that returns to the old style after those two cycles still counts as '
                 'switched: the accuracy after the switch shows it.')
        L.append('')
    L.append('## Notes')
    L.append('')
    for n in notes:                               # scrubbed by main (no local paths)
        L.append(f'- {n}')
    n_ip = int(EP['in_place'].sum())
    if n_ip:
        L.append(f'- {n_ip} episodes count as walking successes with a median stride speed below '
                 f'{cfg["in_place_speed"]} m/s (stepping in place); see in_place_rate in summary.csv.')
    L.append('- M2-M5 use only strides before a fall, so a method that falls often is scored on its surviving '
             'episodes (survivor bias): read them next to the fall rate, walking success and the stride counts. '
             'Commanded-style success counts a fall as a failure.')
    if len(EP) and EP['unconditioned'].any():
        L.append('- Rows "as if commanded": an unconditioned policy (d = 0) scored against both commands; by '
                 'construction its balanced stride accuracy is 0.50 (n/a when it has no strides) and its '
                 'commanded-style success is half its walking success.')
    if len(EP):
        b = EP[EP['base'] & EP['target'].isin(STYLES)]
        mixed = sorted(m for m, x in b.groupby('method') if {'template', 'heldout'} <= set(x['text_kind']))
        if mixed:
            L.append(f'- {", ".join(mixed)}: the headline M2 (and M1, M3-M5) pools the training templates and the '
                     f'held-out paraphrases; M6 gives them separately.')
    L.append('- Never used: the policy posterior Q(c|s), the discriminator, the fork\'s lockstep validation measures.')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')


# ----------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--code-map', action='append', default=[])
    ap.add_argument('--reference', default=os.path.join(gm.REFERENCE_DIR, 'expert_reference.json'))
    ap.add_argument('--expert-strides', default=os.path.join(gm.REFERENCE_DIR, 'expert_strides_100hz.csv'))
    ap.add_argument('--boot', type=int, default=CFG['boot'])
    ap.add_argument('--fd-n', type=int, default=CFG['fd_n'])
    ap.add_argument('--prompts', default=os.path.join(gm.EVAL_ROOT, 'prompts', 'text_eval.json'),
                    help='frozen prompt file; its heldout_paraphrases define the held-out texts of M6')
    ap.add_argument('--no-figures', action='store_true')
    a = ap.parse_args(argv)
    t0 = time.time()
    cfg = dict(CFG, boot=a.boot, fd_n=a.fd_n)
    if not os.path.exists(a.reference):
        raise SystemExit(f'{a.reference} not found: run make_expert_reference.py first')
    ref = sm.load_reference(a.reference)
    ref_med = ref['stomp_reference_medians']
    G = gm.GaitAnalyzer(params=ref['params'], ref_medians=ref_med)
    ctx = Ctx(ref, pd.read_csv(a.expert_strides), cfg)
    maps = parse_code_maps(a.code_map)
    headers = [file_header(p) for p in a.files]
    check_text_maps(maps, headers)
    os.makedirs(a.out, exist_ok=True)
    notes, ep_rows, st_rows, files_info = [], [], [], []
    unmapped = []                                 # files whose conditioned codes have no target style
    for s in STYLES:
        if int(ctx.floor[s].get('n', cfg['fd_n'])) != cfg['fd_n']:
            notes.append(f'FD noise floor of {s}: drawn with {ctx.floor[s]["n"]} strides per set (the expert has '
                         f'fewer than 2 x --fd-n = {2 * cfg["fd_n"]} strides of this style), not with --fd-n '
                         f'{cfg["fd_n"]}; compare FD with it only roughly')
    agents = {}                                   # agent identity: agent_key (agent_sha1; older files: their pkl)
    for h in headers:
        agents.setdefault((h['method'], h['train_seed']), set()).add((agent_key(h), h['seed_index']))
    for (m_, s_), paths in agents.items():
        if len(paths) > 1:
            notes.append(f'WARNING {m_} training seed {s_}: files from {len(paths)} different agents (pkl, '
                         f'--train_seed_index) share this training seed and are pooled as one seed; record each '
                         f'training seed with its own --train-seed')
    heldout, text_style = load_prompts(a.prompts, ref, notes)
    for fi, path in enumerate(a.files):
        t1 = time.time()
        R = rollout_io.load_rollout(path)
        for w in R['warnings']:
            notes.append(f'{os.path.basename(path)}: {w}')
        apply_code_maps(R, maps, notes)
        cm = R['meta'].get('code_map') if isinstance(R.get('meta'), dict) else None
        if isinstance(cm, dict):                 # targets set at recording time (rollout_eval.py --code-map)
            num = lambda x: f'{x:.2f}' if isinstance(x, (int, float)) else 'n/a'   # noqa: E731
            spec = str(cm.get('spec'))            # a JSON file (by its name) or a text map such as A:code0=neutral
            spec = rollout_io.file_name(spec) if spec.lower().endswith('.json') else spec
            notes.append(f'{os.path.basename(path)}: targets set at recording from --code-map '
                         f'{spec} (calibration rollout seed {cm.get("seed")}, margin '
                         f'{num(cm.get("margin"))}, bootstrap stability {num(cm.get("stability"))})' +
                         (f'; map_codes.py warnings: {"; ".join(map(str, cm["warnings"]))}' if cm.get('warnings')
                          else ''))
            if 'agent_match' in cm and cm['agent_match'] is not True:      # recorded by rollout_eval.py since 12-05
                notes.append(f'WARNING {os.path.basename(path)}: the code map {spec} applied at recording ' +
                             ('was calibrated on another agent (another agent_sha1, or for an older map another pkl '
                              'path): the targets may come from another checkpoint\'s codes'
                              if cm['agent_match'] is False else
                              'cannot be told to be of this agent (the map has no agent_sha1): make sure it was '
                              'calibrated on this checkpoint'))
        if R['fps'] != ref['fps']:
            notes.append(f'{os.path.basename(path)}: fps {R["fps"]:g} differs from the reference ({ref["fps"]:g})')
        unk = [n for n, t, d in zip(R['cond_names'], R['target_style'], [R['cond_dim']] * R['K'])
               if t == 'unknown' and d > 0 and not np.isfinite(R['alpha'][R['cond_names'].index(n)])]
        sw_unk = [n for n in unk if int(R['switch_step'][R['cond_names'].index(n)]) >= 0]
        unk = [n for n in unk if n not in sw_unk]
        if unk:
            notes.append(f'{os.path.basename(path)} ({R["method"]} training seed {R["train_seed"]}): conditions {unk} '
                         f'have no target style (InfoGAIL codes?); M2 is not computed for them. Map them with '
                         f'map_codes.py on a separate calibration run and pass --code-map.')
        if sw_unk:
            notes.append(f'{os.path.basename(path)} ({R["method"]} training seed {R["train_seed"]}): switch conditions '
                         f'{sw_unk} have no target styles (a code without a style), so M8 leaves them out; M8 needs '
                         f'both codes mapped.')
        if unk or sw_unk:
            unmapped.append(os.path.basename(path))
        rows, strides = analyze_file(R, fi, G, cfg, ref['train_templates'], heldout)
        ep_rows += rows
        st_rows += strides
        files_info.append(dict(file=os.path.basename(path), method=R['method'], seed=R['train_seed'],
                               rollout_seed=R['seed'], K=R['K'], E=R['E'], T=R['T'], fps=R['fps'],
                               traj=R['traj_path'], traj_sha1=R['traj_sha1']))
        log(f'[file] {os.path.basename(path)}: {R["method"]} training seed {R["train_seed"]} (rollout seed '
            f'{R["seed"]}), K={R["K"]} E={R["E"]} T={R["T"]}, {sum(r["n_strides"] for r in rows)} strides, '
            f'{time.time() - t1:.1f} s')
    # methods compared in one table must start from (and be trained on) the same trajectory file; the expert
    # reference is built from the original file on purpose
    trajs = {f['traj_sha1'] for f in files_info if f['method'] != 'expert' and f['traj_sha1']}
    if len(trajs) > 1:
        notes.append('WARNING the method files were recorded from different trajectory files (reset states and '
                     'termination): ' + ', '.join(f'{f["file"]}: {f["traj"]} ({f["traj_sha1"][:12]})'
                                                  for f in files_info if f['method'] != 'expert') +
                     '. Train and record every method on the same file (rollout_eval.py --traj).')
    unused = sorted({str(m['source']) for m in maps if m['source'] != 'command line'} -
                    {str(m['source']) for m in maps if m.get('used')})
    for src in unused if unmapped else []:        # only matters when codes stayed without a style
        fit = {f: r for m in maps if str(m['source']) == src for f, r in (m.get('fits') or {}).items() if f in unmapped}
        notes.append(f'WARNING --code-map {rollout_io.file_name(src)}: not used; ' +
                     (f'a map in it fits {", ".join(f"{f} ({r})" for f, r in sorted(fit.items()))}' if fit else
                      f'no map in it fits the agent and training seed of {", ".join(unmapped)}') +
                     ', whose codes have no style')
    by_m = {}                                     # episodes per file, per method and training seed
    for f in files_info:
        by_m.setdefault(f['method'], {}).setdefault(f['seed'], set()).add(f['E'])
    for m_, d_ in by_m.items():
        if len(d_) > 1 and len({e for v in d_.values() for e in v}) > 1:
            notes.append(f'WARNING {m_}: its training seeds were recorded with different numbers of episodes ('
                         + ', '.join(f'seed {s_}: E = {"/".join(map(str, sorted(v)))}' for s_, v in d_.items())
                         + '); pooled values weight each seed by its episodes. Record every seed with the same E.')
    EP = pd.DataFrame(ep_rows)
    if len(EP):
        # alpha = 0 / 1 sweep ends count as base conditions only when a method + training seed has no plain base
        # conditions: with the same rollout seed they repeat those episodes exactly and would be counted twice
        is_alpha = np.isfinite(EP['alpha'].to_numpy(float))
        plain = EP[EP['base'] & ~is_alpha].groupby(['method', 'seed']).size()
        dup = EP['base'] & is_alpha & pd.Series(list(zip(EP['method'], EP['seed']))).isin(plain.index).to_numpy()
        if dup.any():
            EP.loc[dup, 'base'] = False
            notes.append('alpha = 0 / 1 sweep ends are not counted as base conditions of '
                         + ', '.join(sorted({f'{m} seed {s}' for m, s in zip(EP.loc[dup, 'method'], EP.loc[dup, 'seed'])}))
                         + ' (the base conditions are in another file; they are still used in M7)')
        txt = EP['text'].astype(str).str.strip().str.lower()
        oth = sorted(EP.loc[(EP['text_kind'] == 'other') & EP['base'], 'text'].unique())
        if oth:
            notes.append(f'{len(oth)} texts are neither training templates nor held-out paraphrases of '
                         f'{os.path.basename(a.prompts)}; they count in M1/M2 but not in M6: ' + '; '.join(oth[:5]) +
                         (' ...' if len(oth) > 5 else ''))
        if heldout is None and (EP['text_kind'] == 'heldout').any():
            notes.append(f'no prompt file ({rollout_io.file_name(a.prompts)}): every text that is not a training '
                         f'template counts as held-out')
        known = txt.map(text_style)
        bad = EP[known.notna() & EP['target'].isin(STYLES) & (known != EP['target'])]
        if len(bad):
            notes.append(f'{bad["text"].nunique()} texts are given with the other style as target, e.g. '
                         f'"{bad["text"].iloc[0]}" -> {bad["target"].iloc[0]}: check the condition file')
    ST = pd.concat(st_rows, ignore_index=True) if st_rows else pd.DataFrame(
        columns=['ep_uid', 'method', 'seed', 'cond', 'slot', 'target', 'stomp_score'] + sm.STYLE_FEATURES + ATTRS)
    t2 = time.time()
    summary, pooled = per_condition(EP, ST, ctx)
    bt, mt = by_target_and_methods(EP, ST, ctx)
    interp, interp_c = interpolation(EP, ST, ctx)
    sw = switching(EP, ST, ctx)
    t3 = time.time()
    EP.to_csv(os.path.join(a.out, 'episodes.csv'), index=False)
    ST.to_csv(os.path.join(a.out, 'strides.csv'), index=False)
    summary.to_csv(os.path.join(a.out, 'summary.csv'), index=False)
    pooled.to_csv(os.path.join(a.out, 'summary_pooled.csv'), index=False)
    bt.to_csv(os.path.join(a.out, 'by_target.csv'), index=False)
    mt.to_csv(os.path.join(a.out, 'methods.csv'), index=False)
    interp.to_csv(os.path.join(a.out, 'interpolation.csv'), index=False)
    interp_c.to_csv(os.path.join(a.out, 'interpolation_curves.csv'), index=False)
    sw.to_csv(os.path.join(a.out, 'switching.csv'), index=False)
    if not a.no_figures:
        import figures
        figures.make_all(a.out, EP, ST, pooled, bt, interp, sw, ctx)
    notes = [rollout_io.scrub_text(n) for n in notes]  # a path from an input file's details shows as its file name
    write_report(os.path.join(a.out, 'report.md'), files_info, notes, EP, mt, bt, interp_c, sw, ctx)
    t4 = time.time()
    for n in notes:
        log('[note] ' + n)
    log(f'[time] gait analysis {t2 - t0:.1f} s, statistics {t3 - t2:.1f} s, figures + report {t4 - t3:.1f} s; '
        f'total {t4 - t0:.1f} s for {len(EP)} episodes')
    log(f'[out]  {os.path.abspath(a.out)}')
    return dict(EP=EP, ST=ST, summary=summary, pooled=pooled, by_target=bt, methods=mt, interp=interp,
                interp_curves=interp_c, switching=sw, notes=notes, times=dict(gait=t2 - t0, stats=t3 - t2, out=t4 - t3))


if __name__ == '__main__':
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    main()
