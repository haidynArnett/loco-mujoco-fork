"""Map unnamed condition codes (InfoGAIL) to styles from a separate calibration run.

    python map_codes.py CALIB.npz [more.npz ...] [--out code_map.json]

Run the calibration rollouts with the same agent but another rollout seed than the test run (different start
states), so the mapping is never chosen on the test episodes. For each file, every condition whose target_style is
'unknown' (and that is not an interpolation point) is analysed like in evaluate.py (same analysis window, same
strides), and its median stomp_score over all strides is computed.
  2 codes:  the code with the higher median -> stomp, the other -> neutral;
            margin = difference of the two medians (1.0 = the distance between typical Neutral and March strides)
  n codes:  each code -> the side of 0.5 its median is on; margin = smallest |median - 0.5| x 2 (also when only one
            of two codes has strides: the other stays unmapped, a partial map)
stability = fraction of 1000 episode-bootstrap replicates that give the same assignment.
Warnings when margin < --min-margin, when a code has no strides, or when two codes get the same style.
The JSON goes to rollout_eval.py --code-map (the test run is then recorded with target styles) or to evaluate.py
--code-map (matched by agent and train_seed, else by method and train_seed). Each map names its agent by the
calibration file's agent_sha1 and the pkl's file name (agent_path), never by a local path; for a calibration file
without agent_sha1 (recorded before it existed) agent_sha1 is the sha1 of the pkl at its absolute agent_path when that
pkl is on this machine (rollout_io.known_sha1), else empty: that map matches by method and train_seed only. It also
keeps each code's condition vector, so evaluate.py can label switch conditions and alpha sweep ends of the test run
by vector (a switch from the code0 vector to the code1 vector becomes e.g. stomp>neutral).
"""
import argparse
import json
import os

import numpy as np

import evaluate as ev
import gait_metrics as gm
import rollout_io
import style_metrics as sm


def map_file(path, G, cfg, templates, B=1000, min_margin=0.3):
    R = rollout_io.load_rollout(path)
    rows, strides = ev.analyze_file(R, 0, G, cfg, templates)
    ks = [k for k in range(R['K']) if R['target_style'][k] == 'unknown' and not np.isfinite(R['alpha'][k])]
    names = [R['cond_names'][k] for k in ks]
    S = {n: np.zeros(0) for n in names}
    ep_of = {n: np.zeros(0, int) for n in names}
    for D in strides:
        n = D['cond'].iloc[0]
        if n in S:
            S[n] = np.concatenate([S[n], D['stomp_score'].to_numpy(float)])
            ep_of[n] = np.concatenate([ep_of[n], D['episode'].to_numpy(int)])
    walk = {n: np.mean([r['walk_success'] for r in rows if r['cond'] == n]) for n in names}
    med = {n: float(np.median(S[n])) if len(S[n]) else np.nan for n in names}
    warn = []
    usable = [n for n in names if np.isfinite(med[n])]
    for n in names:
        if n not in usable:
            warn.append(f'{n} has no strides in the analysis window (falls?): cannot be mapped')
    if len(usable) == 2:
        hi, lo = sorted(usable, key=lambda n: med[n], reverse=True)
        mapping = {hi: 'stomp', lo: 'neutral'}
        margin = med[hi] - med[lo]
    else:
        mapping = {n: 'stomp' if med[n] > 0.5 else 'neutral' for n in usable}
        margin = 2 * min(abs(med[n] - 0.5) for n in usable) if usable else np.nan
    W = sm.boot_weights(np.zeros(R['E'], int), B, seed=0)
    bmed = {n: sm.weighted_median(S[n], W[:, ep_of[n]]) for n in usable}
    if len(usable) == 2:
        same = (bmed[hi] > bmed[lo]).mean()
    elif usable:
        same = np.mean(np.all([(bmed[n] > 0.5) == (mapping[n] == 'stomp') for n in usable], axis=0))
    else:
        same = np.nan
    if usable and margin < min_margin:
        warn.append(f'margin {margin:.2f} < {min_margin}: the codes barely differ in style; the mapping is weak')
    if len(set(mapping.values())) < len(mapping):
        warn.append('several codes map to the same style')
    if usable and len(usable) < len(names):
        warn.append(f'partial map: {[n for n in names if n not in usable]} stay unmapped (M2 is n/a for them); the '
                    f'margin is 2 x |median - 0.5| of the mapped code(s), not a difference between codes')
    return dict(file=rollout_io.file_name(path), method=R['method'], seed=R['seed'], train_seed=R['train_seed'],
                agent_path=rollout_io.file_name(R['agent_path']),
                agent_sha1=rollout_io.known_sha1(R['agent_path'], R['agent_sha1']), mapping=mapping,
                margin=float(margin), stability=float(same),
                median_stomp={n: med[n] for n in names}, n_strides={n: int(len(S[n])) for n in names},
                walk_success_rate={n: float(walk[n]) for n in names}, n_episodes=R['E'],
                vectors={R['cond_names'][k]: R['cond'][k, 0].astype(float).tolist() for k in ks},
                starts_hash=ev.starts_hash(R), warnings=warn)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='+')
    ap.add_argument('--out', default=None, help='write the mappings to this JSON file')
    ap.add_argument('--min-margin', type=float, default=0.3)
    ap.add_argument('--reference', default=os.path.join(gm.REFERENCE_DIR, 'expert_reference.json'))
    a = ap.parse_args(argv)
    ref = sm.load_reference(a.reference)
    G = gm.GaitAnalyzer(params=ref['params'], ref_medians=ref['stomp_reference_medians'])
    maps = []
    for p in a.files:
        m = map_file(p, G, dict(ev.CFG), ref['train_templates'], min_margin=a.min_margin)
        maps.append(m)
        print(f'{os.path.basename(p)}: {m["method"]} training seed {m["train_seed"]}, rollout seed {m["seed"]}, '
              f'{m["n_episodes"]} episodes')
        for n in m['median_stomp']:
            print(f'  {n}: median stomp {m["median_stomp"][n]:.2f} over {m["n_strides"][n]} strides, walking '
                  f'success {m["walk_success_rate"][n]:.2f} -> {m["mapping"].get(n, "unmapped")}')
        print(f'  margin {m["margin"]:.2f}, bootstrap stability {m["stability"]:.3f}')
        for w in m['warnings']:
            print('  WARNING ' + w)
        if m['mapping']:
            print(f'  text form (SEED = this calibration run\'s rollout seed): --code-map "{m["method"]}@{m["seed"]}:' +
                  ','.join(f'{k}={v}' for k, v in m['mapping'].items()) + '"')
        else:
            print('  no map (no code has strides): record the test run without --code-map (M2 is then n/a for these '
                  'codes)')
    if a.out:
        for m in maps:          # file names and sha1 only, no local paths; method and condition names stay as they
            m['warnings'] = rollout_io.scrub_tree(m['warnings'])  # are (they must match the test run's)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(dict(note='code-to-style maps from calibration runs (map_codes.py)', maps=maps), f, indent=1)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
