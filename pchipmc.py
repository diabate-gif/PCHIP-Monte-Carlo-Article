"""
Hybrid PCHIP–Monte Carlo operator for the reconstruction of sparse altimetric water-level series.

Steps / Components of the operators : 
----------
1. Deterministic interpolator: shape-preserving PCHIP (Fritsch–Carlson monotonicity,
   Fritsch–Butland weighted harmonic-mean slopes, one-sided three-point boundary slopes)
2. Level-1 uncertainty: Monte Carlo propagation of the node uncertainties (GUM Supplement 1):
   H_i = h_i + sigma_i * Z_i, Z_i ~ N(0,1) independent; nodes with sigma_i = 0 are deterministic.
3. Level-2 uncertainty: empirical interpolation error eps_gap(dt, s), calibrated by controlled
   pseudo-gaps on a continuous reference series.

"""
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator, Akima1DInterpolator, CubicSpline, interp1d
from scipy.optimize import least_squares

SEED = 42


# ----------------------------------------------------------------------------- data
def load_altimetry(path):
    df = pd.read_csv(path, sep=';', parse_dates=['DATE'], dayfirst=True).sort_values('DATE')
    return df.set_index('DATE')


def load_insitu(path):
    s = pd.read_csv(path, sep=';', parse_dates=['DATE'], dayfirst=True).set_index('DATE')['IN_SITU_WL']
    return s.sort_index()


def node_residuals(alti, insitu, offset, start=None, end=None, exclude_years=None):
    """Altimetry (harmonized) minus in situ on coincident dates."""
    j = alti[['WATER_LEVEL']].join(insitu.rename('INSITU'), how='inner')
    if start is not None:
        j = j[start:end]
    if exclude_years is not None:
        j = j[~j.index.year.isin(exclude_years)]
    return (j['WATER_LEVEL'] - offset - j['INSITU'])


def datum_offset(alti, insitu, start=None, end=None, exclude_years=None):
    """Median of (altimetry - in situ) on coincident dates (robust to outliers)."""
    j = alti[['WATER_LEVEL']].join(insitu.rename('INSITU'), how='inner')
    if start is not None:
        j = j[start:end]
    if exclude_years is not None:
        j = j[~j.index.year.isin(exclude_years)]
    d = j['WATER_LEVEL'] - j['INSITU']
    return float(np.median(d)), len(d)


# ----------------------------------------------------------------------------- interpolators
def make_interp(method, x, y):
    """Return a callable f(xq) for 1-D or column-stacked y (shape n or n x M)."""
    if method == 'pchip':
        return PchipInterpolator(x, y, axis=0, extrapolate=False)
    if method == 'akima':
        return Akima1DInterpolator(x, y, axis=0)
    if method == 'spline':
        return CubicSpline(x, y, axis=0, bc_type='natural')
    if method == 'linear':
        return interp1d(x, y, axis=0, kind='linear', assume_sorted=True)
    raise ValueError(method)


def gap_geometry(t_nodes, t_grid):
    """For each grid day: length dt of the enclosing inter-node interval and normalized position s."""
    k = np.searchsorted(t_nodes, t_grid, side='right') - 1
    k = np.clip(k, 0, len(t_nodes) - 2)
    dt = t_nodes[k + 1] - t_nodes[k]
    s = (t_grid - t_nodes[k]) / dt
    is_node = np.isin(t_grid, t_nodes)
    s[is_node] = 0.0
    return dt.astype(float), s, is_node


# ----------------------------------------------------------------------------- pseudo-gaps
def pseudo_gap_errors(ref, intervals, method='pchip', n_rep=200, seed=SEED, years=None, node_noise=None):
    """
    Controlled pseudo-gap experiment on a continuous daily reference series `ref` (pd.Series).

    """
    rng = np.random.default_rng(seed)
    t = (ref.index - ref.index[0]).days.values.astype(float)
    v = ref.values
    rows = []
    blocks = [(ref.index[0], ref.index[-1])] if years is None else _year_blocks(ref.index, years)
    for (b0, b1) in blocks:
        i0 = ref.index.get_loc(b0); i1 = ref.index.get_loc(b1)
        for _ in range(n_rep):
            pos = i0 + int(rng.integers(0, max(1, int(np.max(intervals)))))
            nodes = [pos]
            while True:
                pos = pos + int(rng.choice(intervals))
                if pos > i1:
                    break
                nodes.append(pos)
            if len(nodes) < 3:
                continue
            nodes = np.array(nodes)
            vn = v[nodes] if node_noise is None else v[nodes] + node_noise(len(nodes), rng)
            f = make_interp(method, t[nodes], vn)
            q = np.arange(nodes[0], nodes[-1] + 1)
            q = q[~np.isin(q, nodes)]
            est = f(t[q])
            dt, s, _ = gap_geometry(t[nodes], t[q])
            rows.append(np.column_stack([dt, s, est - v[q]]))
    a = np.vstack(rows)
    return pd.DataFrame(a, columns=['dt', 's', 'err'])


def _year_blocks(idx, years):
    blocks = []
    yrs = sorted(years)
    # merge consecutive years into contiguous blocks
    cur = [yrs[0], yrs[0]]
    for y in yrs[1:]:
        if y == cur[1] + 1:
            cur[1] = y
        else:
            blocks.append(cur); cur = [y, y]
    blocks.append(cur)
    out = []
    for y0, y1 in blocks:
        sel = idx[(idx.year >= y0) & (idx.year <= y1)]
        if len(sel) > 30:
            out.append((sel[0], sel[-1]))
    return out


class GapErrorModel:
    """sigma_gap(dt, s) = a * dt**b * (4 s (1-s))**c  +  pool of standardized errors."""

    def __init__(self, errs):
        e = errs.copy()
        # binned RMS for a robust fit
        e['dtb'] = pd.cut(e['dt'], bins=[0, 10, 15, 20, 25, 30, 40, 50, 70])
        e['sb'] = pd.cut(e['s'], bins=np.linspace(0, 1, 11))
        g = e.groupby(['dtb', 'sb'], observed=True).agg(dt=('dt', 'mean'), s=('s', 'mean'),
                                                        rms=('err', lambda x: np.sqrt(np.mean(x ** 2))),
                                                        n=('err', 'size')).dropna()
        g = g[g['n'] >= 30]

        def resid(p):
            a, b, c = p
            return np.log(a * g['dt'] ** b * (4 * g['s'] * (1 - g['s'])) ** c) - np.log(g['rms'])

        sol = least_squares(resid, x0=[0.005, 1.0, 0.5], bounds=([1e-6, 0, 0], [10, 3, 3]))
        self.a, self.b, self.c = sol.x
        # standardized errors, taken away from the nodes (0.1 <= s <= 0.9) where sigma_gap is well defined
        mid = (errs['s'] >= 0.1) & (errs['s'] <= 0.9)
        z = (errs['err'][mid] / self.sigma(errs['dt'][mid].values, errs['s'][mid].values)).values
        self.pool = z[np.isfinite(z)]

    def sigma(self, dt, s):
        return self.a * np.asarray(dt, float) ** self.b * (4 * np.asarray(s) * (1 - np.asarray(s))) ** self.c

    def sample(self, dt, s, size, rng):
        sig = self.sigma(dt, s)
        r = rng.choice(self.pool, size=(len(dt), size))
        return sig[:, None] * r


# ----------------------------------------------------------------------------- operator
def reconstruct(t_nodes, h, sigma, t_grid, M=10000, method='pchip', gap_model=None, seed=SEED,
                chunk=1000, node_sigma_extra=0.0, node_pool=None, return_draws=False, quantiles=(0.025, 0.975)):
    """
    Monte Carlo reconstruction on the daily grid.
   
    """
    rng = np.random.default_rng(seed)
    n, T = len(t_nodes), len(t_grid)
    sig = np.sqrt(np.asarray(sigma, float) ** 2 + node_sigma_extra ** 2)
    dt, s, is_node = gap_geometry(t_nodes, t_grid)
    sums = np.zeros(T); sums2 = np.zeros(T)
    draws_all = np.empty((T, M), dtype=np.float32)
    done = 0
    while done < M:
        m = min(chunk, M - done)
        Z = rng.standard_normal((n, m))
        Hs = h[:, None] + sig[:, None] * Z
        if node_pool is not None:  # empirical altimetric node error
            if callable(node_pool):      # continuous distribution: node_pool(size, rng)
                Hs = Hs + node_pool((n, m), rng)
            else:                        # centred residual pool (non-parametric)
                Hs = Hs + rng.choice(node_pool, size=(n, m))
        f = make_interp(method, t_nodes, Hs)
        Y = f(t_grid)  # T x m
        if gap_model is not None:
            gi = ~is_node
            Y[gi] += gap_model.sample(dt[gi], s[gi], m, rng)
        draws_all[:, done:done + m] = Y
        sums += Y.sum(1); sums2 += (Y ** 2).sum(1)
        done += m
    mean = sums / M
    std = np.sqrt(np.maximum(sums2 / M - mean ** 2, 0))
    lo, hi = np.quantile(draws_all, quantiles, axis=1)
    out = dict(mean=mean, std=std, lo=lo, hi=hi, dt=dt, s=s, is_node=is_node)
    if return_draws:
        out['draws'] = draws_all
    return out


# ----------------------------------------------------------------------------- metrics
def metrics(obs, est, lo=None, hi=None):
    obs = np.asarray(obs); est = np.asarray(est)
    e = est - obs
    out = dict(N=len(obs), bias=e.mean(), MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
               NSE=1 - np.sum(e ** 2) / np.sum((obs - obs.mean()) ** 2),
               r=np.corrcoef(obs, est)[0, 1])
    out['R2'] = out['r'] ** 2
    if lo is not None:
        out['PICP'] = np.mean((obs >= lo) & (obs <= hi))
        out['MPIW'] = np.mean(hi - lo)
    return out


class StudentNodeError:
    """Location-free Student-t node error fitted to altimetry-minus-in-situ residuals (heavy tails)."""

    def __init__(self, resid):
        r = np.asarray(resid, float)
        from scipy import stats
        self.df, _, self.scale = stats.t.fit(r - np.median(r), floc=0.0)

    def __call__(self, size, rng):
        return self.scale * rng.standard_t(self.df, size=size)


class ContaminatedNormalNodeError:
    """
    Node error = Gaussian core with probability 1-p, and a wide Gaussian
    'outlier' component with probability p; p and the outlier scale are estimated from the residuals.
    """

    def __init__(self, resid, k=3.0):
        r = np.asarray(resid, float); r = r - np.median(r)
        self.core = 1.4826 * np.median(np.abs(r))
        out = np.abs(r) > k * self.core
        self.p = out.mean()
        self.out = np.sqrt(np.mean(r[out] ** 2)) if out.any() else self.core

    def __call__(self, size, rng):
        z = rng.standard_normal(size)
        is_out = rng.random(size) < self.p
        return np.where(is_out, self.out * z, self.core * z)
