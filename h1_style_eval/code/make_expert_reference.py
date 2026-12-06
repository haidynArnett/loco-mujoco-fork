"""Rebuild reference/expert_reference.json and reference/expert_strides_100hz.csv from h1_style_data.

Runs gait_metrics (default parameters, stomp anchors from labels/style_summary.csv) on both 100 Hz clips and stores
  expert_strides_100hz.csv   one row per expert stride (style = neutral / stomp); the comparison set for M3
  expert_reference.json      stomp anchors, the fixed 9-feature scaler, per-style feature medians and quartiles,
                             stomp-rule accuracy, Frechet noise floors, speed+turn classifier, pelvis tilt / height,
                             the training text templates
Usage: python make_expert_reference.py [--data DIR] [--out-dir DIR]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import gait_metrics as gm
import style_metrics as sm


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', default=gm.DATA)
    ap.add_argument('--out-dir', default=gm.REFERENCE_DIR)
    a = ap.parse_args()
    traj = os.path.join(a.data, 'data', 'h1_neutral_march_100hz.npz')
    summ = os.path.join(a.data, 'labels', 'style_summary.csv')
    tmpl = os.path.join(a.data, 'labels', 'text_templates.json')
    os.makedirs(a.out_dir, exist_ok=True)

    G = gm.GaitAnalyzer(ref_path=summ)                 # anchors from the data, never from an older reference
    z = np.load(traj, allow_pickle=False)
    Q, sp, fps = np.asarray(z['qpos'], float), np.asarray(z['split_points']).astype(int), float(z['frequency'])
    D, pelvis = [], {}
    for c, style in enumerate(('neutral', 'stomp')):
        q = Q[sp[c]:sp[c + 1]]
        r = G.analyze(q, fps)
        d = r.strides.copy()
        d.insert(0, 'style', style)
        D.append(d)
        tilt = gm.pelvis_tilt_deg(q)
        pelvis[style] = dict(tilt_median_deg=float(np.median(tilt)), tilt_max_deg=float(tilt.max()),
                             height_min_m=float(q[:, 2].min()), height_max_m=float(q[:, 2].max()),
                             duration_s=float(len(q) / fps), n_strides=int(len(d)))
    D = pd.concat(D, ignore_index=True)
    D['is_march'] = D['style'] == 'stomp'
    D.to_csv(os.path.join(a.out_dir, 'expert_strides_100hz.csv'), index=False)

    feats = gm.STRIDE_FEATURES + ['stomp_score', 'turn_rate_deg_s', 'turn_rate_signed_deg_s', 'duration_s']
    g = D.groupby('style')[feats]
    scaler = sm.Standardizer(sm.STYLE_FEATURES).fit(D)
    rule = sm.rule_accuracy(D['stomp_score'], D['is_march'])
    rng = np.random.default_rng(0)
    X = {s: scaler(D[D['style'] == s]) for s in ('neutral', 'stomp')}
    floors = {}
    for n in (20, 30, 39):
        floors[str(n)] = {s: sm.fd_noise_floor(X[s], n, 1000, rng) for s in X}
        floors[str(n)]['neutral_vs_stomp_median'] = sm.fd_subsampled(X['neutral'], X['stomp'], n, 200, rng)
    blocks = np.concatenate([np.minimum(np.arange(len(D[D['style'] == s])) * 10 // len(D[D['style'] == s]), 9)
                             for s in ('neutral', 'stomp')])        # 10 contiguous time blocks per style
    nuis = sm.grouped_cv_balanced_acc(D[sm.NUISANCE_FEATURES], D['is_march'], blocks, k=5)
    with open(tmpl, encoding='utf-8') as f:
        templates = json.load(f)
    ref = dict(
        note='Expert reference for h1_style_eval. Strides from h1_neutral_march_100hz.npz with gait_metrics '
             'DEFAULT_PARAMS; compare rollouts processed with the same code. Rebuild with make_expert_reference.py.',
        source=dict(trajectory=os.path.basename(traj), trajectory_bytes=os.path.getsize(traj),   # names only: no
                    style_summary=os.path.basename(summ), text_templates=os.path.basename(tmpl)),  # local paths
        fps=fps, params=G.p,
        stomp_reference_medians=G.ref,
        style_features=sm.STYLE_FEATURES, attributes=sm.ATTRIBUTES, nuisance_features=sm.NUISANCE_FEATURES,
        style_feature_scaler=scaler.to_dict(),
        n_strides={s: int((D['style'] == s).sum()) for s in ('neutral', 'stomp')},
        feature_medians={s: {k: float(v) for k, v in g.median().loc[s].items()} for s in ('neutral', 'stomp')},
        feature_q25={s: {k: float(v) for k, v in g.quantile(0.25).loc[s].items()} for s in ('neutral', 'stomp')},
        feature_q75={s: {k: float(v) for k, v in g.quantile(0.75).loc[s].items()} for s in ('neutral', 'stomp')},
        oracle=dict(stride_acc=rule['acc'], balanced_stride_acc=rule['balanced_acc'],
                    stomp_min={s: float(D.loc[D['style'] == s, 'stomp_score'].min()) for s in ('neutral', 'stomp')},
                    stomp_max={s: float(D.loc[D['style'] == s, 'stomp_score'].max()) for s in ('neutral', 'stomp')},
                    nuisance_speed_turn_cv_balanced_acc=nuis),
        fd_noise_floor=floors,
        pelvis=pelvis,
        train_templates=templates,
    )
    with open(os.path.join(a.out_dir, 'expert_reference.json'), 'w', encoding='utf-8') as f:
        json.dump(ref, f, indent=1)
    med = g.median()
    print(f'strides: {ref["n_strides"]}; stomp-rule accuracy {rule["acc"]:.3f}; '
          f'speed+turn classifier balanced accuracy {nuis:.3f} (chance 0.5)')
    print(med[['stomp_score'] + sm.ATTRIBUTES + sm.NUISANCE_FEATURES].round(3).to_string())
    for n, f in floors.items():
        print(f'FD noise floor n={n}: neutral {f["neutral"]["median"]:.2f} (p95 {f["neutral"]["p95"]:.2f}), '
              f'stomp {f["stomp"]["median"]:.2f} (p95 {f["stomp"]["p95"]:.2f}); '
              f'neutral vs stomp {f["neutral_vs_stomp_median"]:.2f}')
    print('pelvis:', {s: {k: round(v, 3) for k, v in p.items()} for s, p in pelvis.items()})
    print('wrote', os.path.join(a.out_dir, 'expert_reference.json'), 'and expert_strides_100hz.csv')


if __name__ == '__main__':
    main()
