"""Figures for evaluate.py (matplotlib, PNG). Colour always means the commanded style:
Neutral = blue, March = orange, unconditioned / no target = aqua, anything else (switch, mixed) = gray;
expert reference = gray boxes / labelled lines."""
import os
import textwrap

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import style_metrics as sm  # noqa: E402

C = dict(neutral='#257de0', stomp='#f47230', unknown='#00b894', other='#8c8c8c', ink='#191919', ink2='#666666',
         grid='#e6e6e6', band='#d9d9d9')
LABEL = dict(neutral='Neutral commanded', stomp='March commanded', unknown='no style command', other='other')
ATTR_LABEL = dict(knee_max_deg='knee max (deg)', hip_flex_max_deg='hip flexion max (deg)',
                  clearance_cm='swing clearance (cm)', elbow_bend_deg='elbow bend (deg)',
                  cadence_spm='cadence (steps/min)', touchdown_speed_m_s='touch-down speed (m/s)',
                  speed_m_s='speed (m/s)', turn_rate_deg_s='turn rate (deg/s)',
                  turn_rate_signed_deg_s='signed turn rate (deg/s)')
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': C['ink2'], 'axes.labelcolor': C['ink'],
                     'xtick.color': C['ink2'], 'ytick.color': C['ink2'], 'axes.titlesize': 10,
                     'axes.titleweight': 'bold', 'figure.dpi': 110, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})


def style_class(target):
    return target if target in ('neutral', 'stomp', 'unknown') else 'other'


def _grid(ax, axis='y'):
    ax.grid(axis=axis, color=C['grid'], linewidth=0.6)
    ax.set_axisbelow(True)


def _panels(n, ncol_max=4, w=3.6, h=2.8):
    ncol = min(n, ncol_max)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.set_visible(False)
    return fig, axs.ravel()


def survival(out, EP):
    methods = list(dict.fromkeys(EP['method']))
    fig, axs = _panels(len(methods))
    for ax, m in zip(axs, methods):
        Em = EP[EP['method'] == m]
        hz = float(Em['horizon_s'].max())
        t = np.linspace(0, hz, 401)
        seen = set()
        for cond, Ec in Em.groupby('cond', sort=False):
            cls = style_class(Ec['target'].iloc[0])
            u, su = sm.km_curve(Ec['t_fall_s'].to_numpy(float), Ec['fall'].to_numpy(bool))
            s = np.ones(len(t))                      # Kaplan-Meier: a non-fall is censored at its own horizon
            for uj, sj in zip(u, su):
                s[t >= uj] = sj
            ax.step(t, s, where='post', color=C[cls], linewidth=1.5, alpha=0.9,
                    label=LABEL[cls] if cls not in seen else None)
            seen.add(cls)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlim(0, hz)
        ax.set_title(m)
        ax.set_xlabel('time (s)')
        ax.set_ylabel('fraction not fallen')
        _grid(ax)
        ax.legend(loc='lower left', fontsize=8)
    fig.suptitle('Survival over the episode (one line per condition, seeds pooled)', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig_survival.png'))
    plt.close(fig)


def stomp_distributions(out, EP, ST, expert_strides):
    methods = list(dict.fromkeys(EP['method']))
    blocks = []
    for m in methods:
        conds = EP[(EP['method'] == m) & EP['base']].drop_duplicates('cond')
        blocks.append((m, [(c, t) for c, t in zip(conds['cond'], conds['target'])]))
    heights = [len(c) + 2 for _, c in blocks]
    fig, axs = plt.subplots(len(blocks), 1, figsize=(7.5, 0.32 * sum(heights) + 0.9 * len(blocks)), squeeze=False,
                            gridspec_kw=dict(height_ratios=heights), sharex=True)
    for ax, (m, conds) in zip(axs[:, 0], blocks):
        data, labels, colors = [], [], []
        for s, name in (('neutral', 'expert Neutral (clips)'), ('stomp', 'expert March (clips)')):
            data.append(expert_strides.loc[expert_strides['style'] == s, 'stomp_score'].to_numpy(float))
            labels.append(name); colors.append(C['band'])
        for c, t in conds:
            v = ST.loc[(ST['method'] == m) & (ST['cond'] == c), 'stomp_score'].to_numpy(float) if len(ST) else []
            data.append(np.asarray(v, float))
            labels.append(f'{c}  (n={len(v)})'); colors.append(C[style_class(t)])
        pos = np.arange(len(data))[::-1]
        for p, d, col in zip(pos, data, colors):
            if len(d) == 0:
                ax.text(0.0, p, 'no strides', va='center', fontsize=8, color=C['ink2'])
                continue
            q5, q25, q50, q75, q95 = np.percentile(d, [5, 25, 50, 75, 95])
            ax.plot([q5, q95], [p, p], color=C['ink2'], linewidth=1)
            ax.add_patch(plt.Rectangle((q25, p - 0.3), q75 - q25, 0.6, facecolor=col, edgecolor='none', alpha=0.9))
            ax.plot([q50, q50], [p - 0.3, p + 0.3], color=C['ink'], linewidth=2)
        ax.axvline(0.5, color=C['ink'], linewidth=0.8)
        ax.set_yticks(pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_ylim(-0.7, len(data) - 0.3)
        ax.set_title(m, loc='left')
        _grid(ax, 'x')
    axs[-1, 0].set_xlabel('stomp_score per stride (0 = typical Neutral, 1 = typical March; box = quartiles, '
                          'whiskers = 5-95%)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig_stomp_distributions.png'))
    plt.close(fig)


def _sweep_ends(EP, m, g):
    """Commanded style at alpha = 0 and alpha = 1 of a sweep (None when not known)."""
    if EP is None:
        return [None, None]
    d = EP[(EP['method'] == m) & (EP['interp_group'] == g)]
    ends = []
    for a in (0.0, 1.0):
        t = d.loc[np.isclose(d['alpha'].astype(float), a), 'target'].unique()
        ends.append(t[0] if len(t) == 1 and t[0] in ('neutral', 'stomp') else None)
    return ends


def interpolation(out, interp, ref, EP=None):
    if interp is None or not len(interp):
        return
    curves = list(dict.fromkeys(zip(interp['method'], interp['interp_group'])))
    fig, axs = plt.subplots(2, len(curves), figsize=(4.2 * len(curves), 5.2), squeeze=False,
                            gridspec_kw=dict(height_ratios=[2.2, 1]), sharex='col')
    for j, (m, g) in enumerate(curves):
        d = interp[(interp['method'] == m) & (interp['interp_group'] == g)]
        P = d[d['seed'].astype(str) == 'pooled'].sort_values('alpha')
        ax = axs[0, j]
        for s, ds in d[d['seed'].astype(str) != 'pooled'].groupby('seed'):
            ds = ds.sort_values('alpha')
            ax.plot(ds['alpha'], ds['median_stomp'], color=C['other'], linewidth=0.8, alpha=0.7)
        ax.fill_between(P['alpha'], P['median_stomp_lo'], P['median_stomp_hi'], color=C['band'], linewidth=0)
        ax.plot(P['alpha'], P['median_stomp'], color=C['ink'], linewidth=2, marker='o', markersize=4)
        for s in ('neutral', 'stomp'):
            y = ref['feature_medians'][s]['stomp_score']
            ax.axhline(y, color=C[s], linewidth=1)
            ax.text(1.0, y, f' expert {"Neutral" if s == "neutral" else "March"}', color=C['ink2'], fontsize=8,
                    va='center', ha='left', clip_on=False)
        ax.axhline(0.5, color=C['ink2'], linewidth=0.6)
        ax.set_title(f'{m}' + ('' if g in ('default', '') else f' ({g})'))
        ax.set_ylabel('stomp_score (median over strides)')
        _grid(ax)
        ax2 = axs[1, j]
        ax2.bar(P['alpha'], P['fall_rate'], width=0.06, color=C['ink2'])
        ax2.set_ylim(0, 1.0)
        ax2.set_ylabel('fall rate')
        e0, e1 = _sweep_ends(EP, m, g)
        name = dict(neutral='Neutral', stomp='March')
        ax2.set_xlabel(f'alpha (0 = {name[e0]} command, 1 = {name[e1]} command)' if e0 and e1 else 'alpha')
        _grid(ax2)
    title = textwrap.wrap('Median stomp_score per alpha: black = seeds pooled with 95% CI (gray band), thin gray = '
                          'single seeds; bottom: fall rate', width=int(13 * 4.2 * len(curves)))
    fig.suptitle(chr(10).join(title), x=0.01, ha='left', fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.93, 0.98 - 0.03 * len(title)))
    fig.savefig(os.path.join(out, 'fig_interpolation.png'))
    plt.close(fig)


def attributes(out, bt, ref):
    attrs = list(ATTR_LABEL)
    P = bt[bt['seed'].astype(str) == 'pooled']
    methods = list(dict.fromkeys(P['method']))
    groups = ['expert (clips)'] + methods
    fig, axs = plt.subplots(2, 4, figsize=(14, 5.6), squeeze=False)
    for ax, a in zip(axs.ravel(), attrs):
        for gi, gname in enumerate(groups):
            for si, s in enumerate(('neutral', 'stomp')):
                x = gi + (si - 0.5) * 0.36
                if gname == 'expert (clips)':
                    v, lo, hi, col = ref['feature_medians'][s][a], np.nan, np.nan, C[s]
                    ax.bar(x, v, width=0.32, color=col, alpha=0.45, linewidth=0)
                    continue
                r = P[(P['method'] == gname) & (P['target'] == s)]
                if not len(r) or a not in r or not np.isfinite(r[a].iloc[0]):
                    continue
                r = r.iloc[0]
                col = C['unknown'] if r['as_if_commanded'] else C[s]
                if r['as_if_commanded'] and s == 'stomp':
                    continue                       # same strides as the 'neutral' bar
                xx = gi if r['as_if_commanded'] else x
                ax.bar(xx, r[a], width=0.32, color=col, linewidth=0)
                if np.isfinite(r[a + '_lo']):
                    ax.plot([xx, xx], [r[a + '_lo'], r[a + '_hi']], color=C['ink'], linewidth=1)
        for s in ('neutral', 'stomp'):
            ax.axhline(ref['feature_medians'][s][a], color=C[s], linewidth=0.8)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, rotation=30, ha='right', fontsize=8)
        ax.set_title(ATTR_LABEL[a], fontsize=9)
        _grid(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=C[k]) for k in ('neutral', 'stomp', 'unknown')]
    fig.legend(handles, ['Neutral commanded', 'March commanded', 'no style command'], loc='upper right', ncol=3,
               fontsize=8)
    fig.suptitle('Per-stride medians with 95% CI (seeds pooled); lines = expert medians (blue Neutral, orange '
                 'March)', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, 'fig_attributes.png'))
    plt.close(fig)


def switching(out, EP, ST):
    E = EP[EP['target'].astype(str).str.contains('>')]
    if not len(E) or not len(ST):
        return
    keys = list(dict.fromkeys(zip(E['method'], E['cond'])))
    fig, axs = _panels(len(keys), 3, 4.4, 3.0)
    for ax, (m, c) in zip(axs, keys):
        Ec = E[(E['method'] == m) & (E['cond'] == c)]
        old, new = Ec['target'].iloc[0].split('>')
        S = ST[ST['ep_uid'].isin(Ec['ep_uid'])].copy()
        fps = float(Ec['fps'].iloc[0])
        sw = float(Ec['switch_step'].iloc[0]) / fps
        S['t_rel'] = S['start_frame'] / fps - sw
        for ph, col in (('pre', C[old]), ('post', C[new]), ('across', C['other'])):
            d = S[S['phase'] == ph]
            ax.scatter(d['t_rel'], d['stomp_score'], s=10, color=col, alpha=0.6, linewidths=0)
        lab = 'median per 1 s'
        for part in (S[S['t_rel'] < 0], S[S['t_rel'] >= 0]):      # no line across the switch
            if not len(part):
                continue
            bins = np.arange(np.floor(part['t_rel'].min()), np.ceil(part['t_rel'].max()) + 1, 1.0)
            if len(bins) < 2:
                continue
            idx = np.digitize(part['t_rel'], bins)
            mid = [(bins[i - 1] + 0.5, part['stomp_score'][idx == i].median()) for i in range(1, len(bins))
                   if (idx == i).sum() >= 3]
            if mid:
                ax.plot(*zip(*mid), color=C['ink'], linewidth=2, label=lab)
                lab = None
        ax.axvline(0, color=C['ink'], linewidth=0.8)
        ax.axhline(0.5, color=C['ink2'], linewidth=0.6)
        ax.set_title(f'{m}: {c} ({old} to {new})', fontsize=9)
        ax.set_xlabel('stride start relative to the switch (s)')
        ax.set_ylabel('stomp_score')
        _grid(ax)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig_switching.png'))
    plt.close(fig)


def make_all(out, EP, ST, pooled, bt, interp, sw, ctx):
    survival(out, EP)
    stomp_distributions(out, EP, ST, ctx.expert_strides)
    attributes(out, bt, ctx.ref)
    interpolation(out, interp, ctx.ref, EP)
    switching(out, EP, ST)
