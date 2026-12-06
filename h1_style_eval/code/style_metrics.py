"""Style-level statistics on sets of strides (output of gait_metrics). numpy and pandas only.

- stomp-rule accuracy, Spearman rho, ranks
- standardization with a fixed expert scaler, L2 logistic regression (Newton), episode-grouped cross-validation
- Frechet distance on standardized features at a fixed number of strides, with a same-n expert noise floor
- cluster (episode) bootstrap: resampling weights per episode slot, weighted means / medians / ratios
"""
import json

import numpy as np
import pandas as pd

STYLE_FEATURES = ['cadence_spm', 'stride_len_m', 'knee_max_deg', 'hip_flex_max_deg', 'clearance_cm',
                  'touchdown_speed_m_s', 'elbow_bend_deg', 'shoulder_swing_deg', 'pelvis_pitch_deg']
STOMP_FEATURES = ['knee_max_deg', 'hip_flex_max_deg', 'clearance_cm']
ATTRIBUTES = ['knee_max_deg', 'hip_flex_max_deg', 'clearance_cm', 'elbow_bend_deg', 'cadence_spm',
              'touchdown_speed_m_s']                                     # M4
NUISANCE_FEATURES = ['speed_m_s', 'turn_rate_deg_s', 'turn_rate_signed_deg_s']   # M5
STYLES = ('neutral', 'stomp')


# ----------------------------------------------------------------------------- simple statistics
def rankdata(a):
    a = np.asarray(a, float)
    r = np.empty(len(a))
    r[np.argsort(a, kind='mergesort')] = np.arange(1, len(a) + 1)
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def rule_accuracy(score, is_march, thr=0.5):
    """Accuracy of 'March if score > thr'. Returns overall, balanced and per-class error."""
    s, y = np.asarray(score, float), np.asarray(is_march, bool)
    pred = s > thr
    e_n = float(np.mean(pred[~y])) if (~y).any() else np.nan
    e_m = float(np.mean(~pred[y])) if y.any() else np.nan
    return dict(acc=float(np.mean(pred == y)) if len(y) else np.nan, balanced_acc=1 - np.nanmean([e_n, e_m]),
                err_neutral=e_n, err_march=e_m)


# ----------------------------------------------------------------------------- standardization and classifier
class Standardizer:
    def __init__(self, feats, mean=None, std=None):
        self.feats, self.mean, self.std = list(feats), mean, std

    def fit(self, df):
        X = df[self.feats].to_numpy(float)
        self.mean, self.std = X.mean(0), X.std(0, ddof=1)
        self.std = np.where(self.std > 0, self.std, 1.0)
        return self

    def __call__(self, df):
        X = df[self.feats].to_numpy(float) if isinstance(df, pd.DataFrame) else np.asarray(df, float)
        return (X - self.mean) / self.std

    def to_dict(self):
        return dict(feats=self.feats, mean=list(map(float, self.mean)), std=list(map(float, self.std)))

    @classmethod
    def from_dict(cls, d):
        return cls(d['feats'], np.array(d['mean'], float), np.array(d['std'], float))


def logreg_fit(X, y, l2=1.0, iters=100):
    """L2-penalized logistic regression by Newton's method; returns weights with the bias last."""
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])
    w = np.zeros(d + 1)
    P = l2 * np.eye(d + 1)
    P[-1, -1] = 0.0
    y = np.asarray(y, float)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -50, 50)))
        g = Xb.T @ (p - y) + P @ w
        H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + P + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def logreg_proba(X, w):
    return 1 / (1 + np.exp(-np.clip(X @ w[:-1] + w[-1], -50, 50)))


def grouped_cv_balanced_acc(X, y, groups, k=5, l2=1.0):
    """Balanced accuracy of an L2 logistic regression, k-fold CV where all rows of a group (episode slot) stay in
    the same fold; the scaler is fitted on the training folds. NaN if a class or a fold is missing."""
    X, y, groups = np.asarray(X, float), np.asarray(y, bool), np.asarray(groups)
    ok = np.isfinite(X).all(1)
    X, y, groups = X[ok], y[ok], groups[ok]
    ug = np.unique(groups)
    if len(ug) < 2 or y.all() or (~y).all():
        return np.nan
    k = min(k, len(ug))
    fold_of = {g: i % k for i, g in enumerate(np.random.default_rng(0).permutation(ug))}
    fold = np.array([fold_of[g] for g in groups])
    pred = np.zeros(len(y), bool)
    for f in range(k):
        tr, te = fold != f, fold == f
        if not te.any() or y[tr].all() or (~y[tr]).all():
            return np.nan
        mu, sd = X[tr].mean(0), X[tr].std(0, ddof=1)
        sd = np.where(sd > 0, sd, 1.0)
        w = logreg_fit((X[tr] - mu) / sd, y[tr], l2)
        pred[te] = logreg_proba((X[te] - mu) / sd, w) > 0.5
    return float(0.5 * (np.mean(pred[y]) + np.mean(~pred[~y])))


# ----------------------------------------------------------------------------- distribution distances
def _sqrtm_psd(A):
    w, V = np.linalg.eigh((A + A.T) / 2)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def frechet_distance(X, Y):
    """||mu_x - mu_y||^2 + tr(Sx + Sy - 2 (Sx^1/2 Sy Sx^1/2)^1/2) between two sample sets (rows = strides)."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    mx, my = X.mean(0), Y.mean(0)
    Sx, Sy = np.atleast_2d(np.cov(X, rowvar=False)), np.atleast_2d(np.cov(Y, rowvar=False))
    h = _sqrtm_psd(Sx)
    return float(np.sum((mx - my) ** 2) + np.trace(Sx) + np.trace(Sy) - 2 * np.trace(_sqrtm_psd(h @ Sy @ h)))


def frechet_distance_batch(X, Y):
    """frechet_distance for a stack of set pairs: X (r, n, d), Y (r, m, d) -> (r,). Same formula and square roots
    (eigendecomposition of the symmetrized matrices) as frechet_distance."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    mx, my = X.mean(1), Y.mean(1)
    Xc, Yc = X - mx[:, None], Y - my[:, None]
    Sx = np.einsum('rnd,rne->rde', Xc, Xc) / (X.shape[1] - 1)
    Sy = np.einsum('rnd,rne->rde', Yc, Yc) / (Y.shape[1] - 1)
    tr = lambda A: np.trace(A, axis1=1, axis2=2)              # noqa: E731
    w, V = np.linalg.eigh((Sx + np.swapaxes(Sx, 1, 2)) / 2)
    h = (V * np.sqrt(np.clip(w, 0, None))[:, None, :]) @ np.swapaxes(V, 1, 2)
    M = h @ Sy @ h
    lam = np.linalg.eigvalsh((M + np.swapaxes(M, 1, 2)) / 2)
    return np.sum((mx - my) ** 2, axis=1) + tr(Sx) + tr(Sy) - 2 * np.sqrt(np.clip(lam, 0, None)).sum(1)


def fd_subsampled(X, Ref, n, reps, rng):
    """Median over `reps` draws of FD(n strides of X, n strides of Ref), both drawn without replacement.
    X, Ref: standardized feature matrices. NaN if X has fewer than n rows."""
    X = X[np.isfinite(X).all(1)]
    if len(X) < n or len(Ref) < n:
        return np.nan
    return float(np.median([frechet_distance(X[rng.choice(len(X), n, replace=False)],
                                             Ref[rng.choice(len(Ref), n, replace=False)]) for _ in range(reps)]))


def fd_noise_floor(Ref, n, reps, rng):
    """FD between two disjoint random n-subsets of the same expert stride set (sampling noise only)."""
    n = min(n, len(Ref) // 2)
    v = []
    for _ in range(reps):
        p = rng.permutation(len(Ref))
        v.append(frechet_distance(Ref[p[:n]], Ref[p[n:2 * n]]))
    v = np.array(v)
    return dict(n=int(n), median=float(np.median(v)), p95=float(np.percentile(v, 95)))


def wasserstein1(a, b):
    """W1 between two 1-D empirical distributions (integral of |F_a - F_b|)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    v = np.sort(np.concatenate([a, b]))
    Fa = np.searchsorted(a, v[:-1], side='right') / len(a)
    Fb = np.searchsorted(b, v[:-1], side='right') / len(b)
    return float(np.sum(np.abs(Fa - Fb) * np.diff(v)))


# ----------------------------------------------------------------------------- cluster bootstrap
def boot_weights(slot_strata, B, seed=0):
    """Resampling counts (B, n_slots): within each stratum (training seed) draw as many slots as it has, with
    replacement. A slot is one episode index of one rollout file; all conditions of that file share it, so the
    paired design (same start states for every condition) is kept."""
    strata = np.asarray(slot_strata)
    W = np.zeros((B, len(strata)))
    rng = np.random.default_rng(seed)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        n = len(idx)
        draws = rng.integers(0, n, size=(B, n)) + n * np.arange(B)[:, None]
        W[:, idx] = np.bincount(draws.ravel(), minlength=B * n).reshape(B, n)
    return W


def lower_median(x):
    """The ceil(n/2)-th smallest finite value (NaN if none). With censored values (non-falls at the horizon) this
    is the median of the survival curve: the first time at which at least half of the episodes have fallen."""
    x = np.sort(np.asarray(x, float)[np.isfinite(np.asarray(x, float))])
    return float(x[(len(x) - 1) // 2]) if len(x) else np.nan


def km_median(t, event, W=None, tol=1e-9):
    """Kaplan-Meier median of times t: event True = a fall at t, False = censored at t (an episode that reached
    its horizon). The median is the first fall time at which the survival curve is <= 0.5. If the curve stays above
    0.5 the median is censored: the value is then the longest time (the horizon) and the flag is True. With one
    common horizon this equals lower_median of the times, non-falls at the horizon.
    W (B, n) resampling counts -> (medians (B,), censored (B,)); W None -> (median, censored) of the plain sample."""
    t, ev = np.asarray(t, float), np.asarray(event, bool)
    ok = np.isfinite(t)
    t, ev = t[ok], ev[ok]
    single = W is None
    W = np.ones((1, len(t))) if single else np.atleast_2d(np.asarray(W, float))[:, ok]
    med, cens = np.full(W.shape[0], np.nan), np.zeros(W.shape[0], bool)
    if len(t):
        u = np.unique(t[ev])                                       # fall times
        at_risk = W @ (t[:, None] >= u[None, :]).astype(float)    # (B, J): weight still standing at u_j
        falls = W @ ((t[:, None] == u[None, :]) & ev[:, None]).astype(float)
        with np.errstate(invalid='ignore', divide='ignore'):
            S = np.cumprod(1 - np.where(at_risk > 0, falls / np.where(at_risk > 0, at_risk, 1), 0.0), axis=1)
        hit = S <= 0.5 + tol
        got = hit.any(1) if len(u) else np.zeros(W.shape[0], bool)
        if len(u):
            med[got] = u[hit.argmax(1)[got]]
        tmax = np.where(W > 0, t[None, :], -np.inf).max(1)
        rest = ~got & np.isfinite(tmax)
        med[rest], cens[rest] = tmax[rest], True
    return (float(med[0]), bool(cens[0])) if single else (med, cens)


def km_curve(t, event):
    """Kaplan-Meier survival curve: fall times u and the survival S(u) just after each (step function)."""
    t, ev = np.asarray(t, float), np.asarray(event, bool)
    u = np.unique(t[ev & np.isfinite(t)])
    at_risk = (t[:, None] >= u[None, :]).sum(0)
    falls = ((t[:, None] == u[None, :]) & ev[:, None]).sum(0)
    return u, np.cumprod(1 - falls / np.maximum(at_risk, 1))


def weighted_median(v, W, lower=False):
    """Median of v under each row of weights W (B, n) (integer resampling counts); NaN for empty rows.
    With unit weights this equals np.median; lower=True gives lower_median (no averaging of the two middle values)."""
    v = np.asarray(v, float)
    W = np.atleast_2d(np.asarray(W, float))
    ok = np.isfinite(v)
    v, W = v[ok], W[:, ok]
    out = np.full(W.shape[0], np.nan)
    if len(v) == 0:
        return out
    o = np.argsort(v, kind='mergesort')
    v, W = v[o], W[:, o]
    c = np.cumsum(W, axis=1)
    tot = c[:, -1]
    half = tot / 2
    lo = (c >= half[:, None]).argmax(1)
    hi = (c > half[:, None]).argmax(1)
    good = tot > 0
    out[good] = v[lo[good]] if lower else 0.5 * (v[lo[good]] + v[hi[good]])
    return out


def weighted_mean(x, W):
    """Mean of x (NaN ignored) under each row of W -> (B,)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    W = np.atleast_2d(W)
    num = W[:, ok] @ x[ok]
    den = W[:, ok].sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def weighted_ratio(a, b, W):
    """sum(a) / sum(b) under each row of W -> (B,); NaN where sum(b) = 0."""
    W = np.atleast_2d(W)
    num, den = W @ np.asarray(a, float), W @ np.asarray(b, float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def ci(boot, level=95, min_share=0.95):
    """Percentile interval of the bootstrap values. (NaN, NaN) when fewer than 20 values, or less than `min_share`
    of them, are finite: an interval over only the replicates in which the value happens to exist would look
    narrower than it is (e.g. a stride metric that only one episode slot can supply)."""
    b = np.asarray(boot, float).ravel()
    n = len(b)
    b = b[np.isfinite(b)]
    if len(b) < 20 or len(b) < min_share * n:
        return np.nan, np.nan
    a = (100 - level) / 2
    return float(np.percentile(b, a)), float(np.percentile(b, 100 - a))


# ----------------------------------------------------------------------------- interpolation
def interpolation_curve_stats(alpha, med, ep_alpha=None, ep_score=None, min_span=0.1):
    """alpha grid and the median stomp per alpha -> monotonicity / smoothness summary.
    span = median at the last alpha - median at the first alpha: NaN when an end alpha has no strides (a span
    between inner alphas would look like the whole sweep). jump_ratio = largest |difference| between neighbouring
    alphas / |span|: NaN when any alpha has no strides (a gap merges two steps into one) or when |span| < min_span
    (the command has almost no effect, so the ratio would be meaningless). Spearman rho uses the alphas with strides
    (n_alpha_with_strides of n_alpha)."""
    alpha, med = np.asarray(alpha, float), np.asarray(med, float)
    o = np.argsort(alpha)
    alpha, med = alpha[o], med[o]
    ok = np.isfinite(med)
    a, m = alpha[ok], med[ok]
    full = bool(len(ok) > 1 and ok.all())
    ends = bool(len(ok) > 1 and ok[0] and ok[-1])
    d = np.diff(med) if full else np.zeros(0)
    span = float(med[-1] - med[0]) if ends else np.nan
    i = int(np.argmax(np.abs(d))) if len(d) else 0
    out = dict(n_alpha=int(len(alpha)), n_alpha_with_strides=int(ok.sum()),
               spearman_medians=spearman(a, m), span=span,
               max_jump=float(np.abs(d).max()) if len(d) else np.nan,
               max_jump_between=f'{alpha[i]:g}-{alpha[i + 1]:g}' if len(d) else '',
               jump_ratio=float(np.abs(d).max() / abs(span)) if len(d) and abs(span) >= min_span else np.nan,
               frac_increasing_steps=float(np.mean(d > 0)) if len(d) else np.nan)
    if ep_alpha is not None:
        out['spearman_episodes'] = spearman(ep_alpha, ep_score)
    return out


def load_reference(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)
