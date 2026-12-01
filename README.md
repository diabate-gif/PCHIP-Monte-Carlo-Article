# Hybrid PCHIP - Monte Carlo Operator with Probabilistic Uncertainty Envelope for Continuous Reconstruction of Altimetric Water Level Time Series: Application to Kossou Lake, Côte d’Ivoire 

Code accompanying the revised manuscript PAPER024731-1 (IJITCS).

## Files

| File | Content |
|---|---|
| `pchipmc.py` | Operator: PCHIP interpolation, Monte Carlo propagation, pseudo-gap calibration of the interpolation error, node-error model, metrics |
| `exp.py` | Validation and experiments: leave-one-year-out cross-validation, block split, datum-offset sensitivity, ablation, bootstrap tests, residual analysis, extremes, pseudo-gap benchmark |
| `conv.py` | Execution times, convergence with the number of Monte Carlo trials M, JCGM 101 numerical-tolerance check |
| `figs.py` | Figures of the manuscript (300 dpi) |
| `data/alti.csv` | DAHITI series (DATE; WATER_LEVEL; WSE_U), 205 observations, 2015-08-03 to 2025-12-21 |
| `data/insitu.csv` | In situ series (DATE; IN_SITU_WL), daily, 2015-08-03 to 2022-04-20 (not redistributable without institutionnal agreements) |

## Reproduce

```bash
python exp.py    # writes out/results.json (about 1.5 min on 2 vCPU)
python conv.py   # writes out/conv.json (about 5 min)
python figs.py   # writes fig/*.png
```

Requirements: Python ≥ 3.10, numpy, pandas, scipy, matplotlib. All random draws use
`numpy.random.default_rng(42)` (seed 42) unless stated otherwise in the scripts.
