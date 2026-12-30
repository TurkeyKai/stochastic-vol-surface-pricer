# Stochastic Volatility Surface & Derivatives Pricer

[![CI](https://github.com/TurkeyKai/stochastic-vol-surface-pricer/actions/workflows/ci.yml/badge.svg)](https://github.com/TurkeyKai/stochastic-vol-surface-pricer/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

A zero-dependency quantitative finance library and CLI for **derivatives pricing, 1st/2nd-order Greeks, SABR volatility smile calibration, Heston stochastic volatility valuation, and American option lattices**.

Built by **Kai Teng** (Actuarial Science Specialist & Statistics/Math Minor, University of Toronto).

---

## Key Capabilities

- **Black-Scholes-Merton (`black_scholes.py`)**: Exact pricing with continuous dividend yield $q$, full analytical **1st & 2nd order Greeks** ($\Delta, \Gamma, \mathcal{V}, \Theta, \rho$, **Vanna**, **Volga/Vomma**), and safeguarded Newton-Raphson **Implied Volatility solver**.
- **SABR Volatility Surface Calibration (`sabr.py`)**: Hagan et al. (2002) implied volatility formula with multi-start Nelder-Mead calibration of $(\alpha, \rho, \nu)$ across equity/rates option smiles.
- **Heston Stochastic Volatility (`heston.py`)**:
  - Semi-analytical **Fourier integration** using the Albrecher et al. (2007) numerically stable ("little Heston trap"-free) characteristic function.
  - **Antithetic Full-Truncation Euler Monte Carlo** supporting **European, Arithmetic Asian, Up-and-Out, and Down-and-Out Barrier** options with standard error estimates.
- **American Options (`american.py`)**: Recombining **Cox-Ross-Rubinstein (CRR)** binomial lattice with explicit **Early Exercise Premium (EEP)** decomposition.
- **Local LM Studio Vol-Surface Desk Copilot (`lm_studio.py`)**: Zero-dependency `urllib.request` client for `http://localhost:1234/v1` reviewing SABR RMSE, Heston Feller convergence, and Vanna/Volga hedging with automatic offline fallback.
- **Interactive HTML Report (`report.py`)**: Generates a standalone SVG-charted SABR smile calibration and cross-model valuation dashboard (`docs/sample_report.html`).

---

## Verified Output Snapshot

```bash
PYTHONPATH=src python3 -m vol_pricer --mc-paths 6000 --seed 42 --report docs/sample_report.html
PYTHONPATH=src python3 -m vol_pricer --mc-paths 2000 --lm-studio
```

```text
=== Black-Scholes-Merton (S=100.0, K=100.0, T=1.0y, r=4.50%, vol=22.00%) ===
Call=10.9443 | Delta=0.6234 | Gamma=0.0173 | Vega=37.9687 | Theta=-6.4896 | Vanna=-0.1632 | Volga=5.1325
SABR Calibration  : alpha=2.2000, rho=-0.6500, nu=0.5500 (RMSE=0.000 bps)
Heston Analytic   : 10.7921 (Feller ratio=1.58)
Heston MC Euro    : 10.8580 +/- 0.1047 (6000 paths)
Heston MC Asian   : 6.0197 +/- 0.0588
CRR American Put  : 6.9966 (European=6.5331, EEP=+0.4635)
```

---

## Quick Start

```python
from vol_pricer import (
    HestonParams,
    SABRParams,
    bsm_price_and_greeks,
    calibrate_sabr_smile,
    crr_binomial_price,
    heston_european_price,
    heston_mc_price,
    sabr_implied_vol,
)

# 1. Black-Scholes-Merton 1st & 2nd order Greeks
bsm = bsm_price_and_greeks(spot=100, strike=100, maturity=1.0, rate=0.045, vol=0.22)
print(f"Price={bsm.price:.4f}, Delta={bsm.delta:.4f}, Vanna={bsm.vanna:.4f}, Volga={bsm.volga:.4f}")

# 2. Heston Semi-Analytical vs Antithetic Monte Carlo
hp = HestonParams(v0=0.0484, kappa=2.0, theta=0.0484, sigma_v=0.35, rho=-0.70)
print("Heston Analytic:", round(heston_european_price(100, 100, 1.0, 0.045, hp), 4))
mc = heston_mc_price(100, 100, 1.0, 0.045, hp, exotic_type="asian", n_paths=6000)
print(f"Heston Asian MC: {mc.price:.4f} +/- {mc.std_error:.4f}")
```

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## References

- Hagan, P. S., Kumar, D., Lesniewski, A. S., & Woodward, D. E. (2002). *Managing smile risk*. Wilmott Magazine, 84–108.
- Heston, S. L. (1993). *A closed-form solution for options with stochastic volatility*. Review of Financial Studies, 6(2), 327–343.
- Albrecher, H., Mayer, P., Schoutens, W., & Tistaert, J. (2007). *The little Heston trap*. Wilmott Magazine, 83–92.


---

## Beginner-Friendly Step-by-Step Guide (EN + 中文详解)

> **New to Derivatives & Volatility Surfaces? Start here! / 金融衍生品与波动率曲面零基础入门**

1. **Step 1 — Start with Black-Scholes & Greeks (从 BSM 与希腊字母开始)**  
   Black-Scholes assumes constant volatility $\sigma$. **Delta ($\Delta$)** measures price sensitivity to the stock, **Gamma ($\Gamma$)** measures curvature, **Vega ($\mathcal{V}$)** measures sensitivity to volatility, while **Vanna & Volga** are 2nd-order cross-sensitivities used on real options desks.
2. **Step 2 — Why SABR & Heston? (为什么真实市场需要 SABR 和 Heston？)**  
   Real market options exhibit a **Volatility Smile / Skew** (out-of-the-money puts trade at higher implied vol than calls). `calibrate_sabr_smile` fits $(\alpha, \rho, \nu)$ to match the observed smile; `heston_european_price` & `heston_mc_price` let variance itself evolve randomly so you can price path-dependent **Asian & Barrier** exotics.
3. **Step 3 — Run & Open the Warm-Toned HTML Report (一键运行并打开报告)**  
   ```bash
   PYTHONPATH=src python3 -m vol_pricer --mc-paths 6000 --seed 42 --report docs/sample_report.html
   ```
   Open `docs/sample_report.html` to view the fitted SABR volatility smile curve and cross-model pricing comparison.
