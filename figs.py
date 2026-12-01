"""Generating figures for the PCHIP-MC article (300 dpi, fonts >= 8 pt)."""

import sys, json, pickle; sys.path.insert(0, '.')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
from pchipmc import *

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
                     'savefig.dpi': 300, 'figure.dpi': 100})
INK = '#222222'; BLUE = '#2a78d6'; BAND = '#b7d3f6'; ORANGE = '#eb6834'; AQUA = '#1baf7a'; YEL = '#eda100'; GREY = '#8a8a8a'
O = 'fig/'
import os; os.makedirs(O, exist_ok=True)

al = load_altimetry('data/alti.csv'); ins = load_insitu('data/insitu.csv')
VAL0, VAL1 = '2016-03-27', '2022-04-20'
t0 = al.index[0]; tn = (al.index - t0).days.values.astype(float)
grid = pd.date_range(al.index[0], al.index[-1]); tg = (grid - t0).days.values.astype(float)
R = json.load(open('out/results.json')); C = json.load(open('out/conv.json'))
preds = pickle.load(open('out/cv_preds.pkl', 'rb')); pr = preds['PCHIP + MC (U2)']
val = ins[VAL0:VAL1]; off = R['insample']['offset']
alh = al.WATER_LEVEL - off

# ---------------------------------------------------------------- Fig.1 distributions and residuals
err = pr['mean'] - val
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.2))
b = np.linspace(180.5, 191.5, 34)
ax[0, 0].hist(val, b, density=True, color=GREY, alpha=0.55, label='In situ')
ax[0, 0].hist(pr['mean'], b, density=True, histtype='step', color=BLUE, lw=1.6, label='PCHIP–MC')
xs = np.linspace(180, 192, 400)
ax[0, 0].plot(xs, stats.gaussian_kde(val)(xs), color=INK, lw=1); ax[0, 0].plot(xs, stats.gaussian_kde(pr['mean'])(xs), color=BLUE, lw=1, ls='--')
ax[0, 0].set(title='(a) Histograms and KDE', xlabel='Water level (m)', ylabel='Density'); ax[0, 0].legend(frameon=False)
for s, c, l, ls in [(val, INK, 'In situ', '-'), (pr['mean'], BLUE, 'PCHIP–MC', '--')]:
    v = np.sort(s.values); ax[0, 1].plot(v, np.arange(1, len(v) + 1) / len(v), color=c, lw=1.4, ls=ls, label=l)
ax[0, 1].set(title='(b) Cumulative distribution', xlabel='Water level (m)', ylabel='F(x)'); ax[0, 1].legend(frameon=False)
ax[1, 0].hist(err, np.linspace(-1, 1, 81), color=BLUE, alpha=0.8)
ax[1, 0].set(title='(c) Residuals (reconstructed − in situ)', xlabel='Residual (m)', ylabel='Days'); ax[1, 0].axvline(0, color=INK, lw=0.8)
ax[1, 1].scatter(val, err, s=4, color=BLUE, alpha=0.35, linewidths=0)
ax[1, 1].axhline(0, color=INK, lw=0.8); ax[1, 1].set_ylim(-2.4, 2.1)
ax[1, 1].set(title='(d) Residuals versus in situ level', xlabel='In situ water level (m)', ylabel='Residual (m)')
fig.tight_layout(); fig.savefig(O + 'Fig1_distributions.png'); plt.close(fig)

# ---------------------------------------------------------------- Fig.2 time series with band
fig, ax = plt.subplots(figsize=(7.2, 3.7))
ax.fill_between(pr.index, pr['lo'], pr['hi'], color=BAND, lw=0, label='95% coverage interval')
ax.plot(val.index, val, color=INK, lw=1.0, label='In situ (CIE)')
ax.plot(pr.index, pr['mean'], color=BLUE, lw=1.0, ls='--', label='PCHIP–MC (cross-validated)')
nd = alh[VAL0:VAL1]; ax.scatter(nd.index, nd, s=10, color=ORANGE, zorder=3, label='DAHITI observations', linewidths=0)
ax.set(ylabel='Water level (m)'); ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.1), fontsize=8)
fig.tight_layout(); fig.savefig(O + 'Fig2_timeseries.png'); plt.close(fig)

# ---------------------------------------------------------------- Fig.3 overshoot illustration (spline vs PCHIP)
h = al.WATER_LEVEL.values - off
w0, w1 = pd.Timestamp('2023-03-01'), pd.Timestamp('2024-01-15')
m = (grid >= w0) & (grid <= w1); mn = (al.index >= w0) & (al.index <= w1)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for a, meth, col, ttl in [(ax[0], 'spline', AQUA, '(a) Natural cubic spline (C²)'), (ax[1], 'pchip', BLUE, '(b) PCHIP (C¹, monotone)')]:
    f = make_interp(meth, tn, h)
    a.plot(grid[m], f(tg[m]), color=col, lw=1.4, label=meth.upper() if meth == 'pchip' else 'Spline')
    a.scatter(al.index[mn], h[mn], s=14, color=ORANGE, zorder=3, linewidths=0, label='DAHITI observations')
    a.set_title(ttl); a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3, 5, 7, 9, 11])); a.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    for lab in a.get_xticklabels(): lab.set_rotation(30); lab.set_ha('right')
ax[0].set_ylabel('Water level (m)'); ax[0].legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(O + 'Fig3_overshoot.png'); plt.close(fig)

# ---------------------------------------------------------------- Fig.4 residual distribution (Q-Q)
rr = pickle.load(open('out/resid.pkl', 'rb'))['r']
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
(osm, osr), (sl, ic, _) = stats.probplot(rr.values, dist='norm')
ax[0].scatter(osm, osr, s=10, color=BLUE, linewidths=0); ax[0].plot(osm, sl * osm + ic, color=INK, lw=0.8)
mad = R['residuals']['robust_sd']; ax[0].plot(osm, mad * osm + np.median(rr), color=ORANGE, lw=0.8, ls='--')
ax[0].set(title='(a) Normal Q–Q plot', xlabel='Theoretical quantiles', ylabel='Residual (m)')
(lambda *a, **k: None)(0.04, 0.95, 'Shapiro–Wilk W = %.3f, p < 10⁻¹⁰\nWithout 6 outliers: W = %.3f, p = %.2f' % (
    R['residuals']['shapiro_W'], R['residuals']['shapiro_W_trim'], R['residuals']['shapiro_p_trim']), transform=ax[0].transAxes, va='bottom', ha='right', fontsize=8) if False else ax[0].text(0.97, 0.05, 'Shapiro–Wilk W = %.3f, p < 10⁻¹⁰\nWithout 6 outliers: W = %.3f, p = %.2f' % (R['residuals']['shapiro_W'], R['residuals']['shapiro_W_trim'], R['residuals']['shapiro_p_trim']), transform=ax[0].transAxes, va='bottom', ha='right', fontsize=8)
ax[1].hist(rr, np.linspace(-1.9, 0.6, 51), density=True, color=GREY, alpha=0.6, label='Residuals (n = %d)' % len(rr))
xs = np.linspace(-1.9, 0.6, 500); nm = R['node_error_model']
pdf = (1 - nm['p']) * stats.norm.pdf(xs, 0, nm['core']) + nm['p'] * stats.norm.pdf(xs, 0, nm['outlier_scale'])
ax[1].plot(xs, pdf, color=BLUE, lw=1.4, label='Contaminated normal'); ax[1].plot(xs, stats.norm.pdf(xs, 0, rr.std()), color=INK, lw=0.9, ls='--', label='Gaussian (same SD)')
ax[1].set(title='(b) Node-error distribution', xlabel='Altimetry − in situ (m)', ylabel='Density'); ax[1].legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(O + 'Fig4_residuals_QQ.png'); plt.close(fig)

# ---------------------------------------------------------------- Fig.5 convergence
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
for lev, col, lab in [('0', GREY, 'Measurement uncertainty only'), ('2', BLUE, 'Full uncertainty model')]:
    rows = C['convergence'][lev]; Ms = [r['M'] for r in rows]
    w = np.array([r['width'] for r in rows]); ax[0].plot(Ms, 100 * (w / w[-1] - 1), 'o-', ms=3.5, color=col, lw=1.2, label=lab)
    lo = np.array([r['lo_day'] for r in rows]); hi = np.array([r['hi_day'] for r in rows])
    if lev == '2':
        ax[1].plot(Ms, lo - lo[-1], 'o-', ms=3.5, color=BLUE, lw=1.2, label='2.5% quantile')
        ax[1].plot(Ms, hi - hi[-1], 's--', ms=3.5, color=ORANGE, lw=1.2, label='97.5% quantile')
for a in ax:
    a.set_xscale('log'); a.axvline(10000, color=INK, lw=0.6, ls=':'); a.axvline(50000, color=INK, lw=0.6, ls=':')
ax[0].set(title='(a) Mean interval width', xlabel='Number of Monte Carlo trials M', ylabel='Deviation from M = 10⁵ (%)'); ax[0].legend(frameon=False)
ax[1].set(title='(b) Bounds on the widest-interval day', xlabel='Number of Monte Carlo trials M', ylabel='Deviation from M = 10⁵ (m)'); ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(O + 'Fig5_convergence.png'); plt.close(fig)

# ---------------------------------------------------------------- Fig.6 failure case 2018
w0, w1 = pd.Timestamp('2018-06-01'), pd.Timestamp('2018-12-31')
s = pr[w0:w1]; v = val[w0:w1]; nd = alh[w0:w1]
fig, ax = plt.subplots(figsize=(7.0, 3.2))
ax.fill_between(s.index, s['lo'], s['hi'], color=BAND, lw=0, label='95% coverage interval')
ax.plot(v.index, v, color=INK, lw=1.2, label='In situ (CIE)'); ax.plot(s.index, s['mean'], color=BLUE, lw=1.2, ls='--', label='PCHIP–MC')
ax.scatter(nd.index, nd, s=18, color=ORANGE, zorder=3, linewidths=0, label='DAHITI observations')
ax.annotate('27 Aug 2018: DAHITI level\n1.78 m below the gauge', xy=(pd.Timestamp('2018-08-27'), nd['2018-08-27']), xytext=(pd.Timestamp('2018-06-10'), 187.6),
            fontsize=8, arrowprops=dict(arrowstyle='->', color=INK, lw=0.7))
ax.annotate('54-day gap without observation', xy=(pd.Timestamp('2018-09-23'), 191.6), fontsize=8, ha='center')
ax.annotate('', xy=(pd.Timestamp('2018-08-27'), 191.3), xytext=(pd.Timestamp('2018-10-20'), 191.3), arrowprops=dict(arrowstyle='<->', color=INK, lw=0.7))
ax.set(ylabel='Water level (m)'); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')); ax.legend(frameon=False, loc='lower right')
fig.tight_layout(); fig.savefig(O + 'Fig6_failure_2018.png'); plt.close(fig)
print('figures written')
