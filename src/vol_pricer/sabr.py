"""Hagan et al. (2002) SABR stochastic volatility model & smile calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SABRParams:
    """Parameters for the SABR stochastic volatility model."""

    alpha: float  # Initial volatility level (> 0)
    beta: float   # CEV backbone exponent in [0, 1]
    rho: float    # Spot-vol correlation in (-1, 1)
    nu: float     # Vol-of-vol (>= 0)


@dataclass
class SABRCalibrationResult:
    """Output of fitting a SABR smile to market implied volatilities."""

    params: SABRParams
    forward: float
    maturity: float
    strikes: list[float]
    market_vols: list[float]
    fitted_vols: list[float]
    rmse: float
    max_abs_error: float


def sabr_implied_vol(
    forward: float,
    strike: float,
    maturity: float,
    params: SABRParams,
) -> float:
    """Compute Black-76 implied volatility under Hagan et al. (2002) approximation."""
    alpha, beta, rho, nu = params.alpha, params.beta, params.rho, params.nu
    if forward <= 0 or strike <= 0 or maturity <= 0:
        raise ValueError("forward, strike, and maturity must be positive.")
    if alpha <= 0 or not (0.0 <= beta <= 1.0) or not (-0.9999 < rho < 0.9999) or nu < 0:
        raise ValueError("Invalid SABR parameters.")

    one_minus_beta = 1.0 - beta

    # ATM limit F == K
    if abs(forward - strike) < 1e-12 * forward:
        f_pow = forward ** one_minus_beta
        term1 = ((one_minus_beta ** 2) / 24.0) * (alpha * alpha) / (f_pow * f_pow)
        term2 = 0.25 * (rho * beta * nu * alpha) / f_pow
        term3 = ((2.0 - 3.0 * rho * rho) / 24.0) * (nu * nu)
        return (alpha / f_pow) * (1.0 + (term1 + term2 + term3) * maturity)

    log_fk = math.log(forward / strike)
    fk_mid = (forward * strike) ** (0.5 * one_minus_beta)
    z = (nu / alpha) * fk_mid * log_fk if nu > 1e-12 else 0.0

    if abs(z) < 1e-8:
        z_over_xz = 1.0
    else:
        disc = math.sqrt(max(1e-15, 1.0 - 2.0 * rho * z + z * z))
        xz = math.log((disc + z - rho) / (1.0 - rho))
        z_over_xz = z / xz

    denom_corr = (
        1.0
        + ((one_minus_beta ** 2) / 24.0) * (log_fk ** 2)
        + ((one_minus_beta ** 4) / 1920.0) * (log_fk ** 4)
    )
    time_corr = (
        1.0
        + (
            ((one_minus_beta ** 2) / 24.0) * (alpha * alpha) / (fk_mid * fk_mid)
            + 0.25 * (rho * beta * nu * alpha) / fk_mid
            + ((2.0 - 3.0 * rho * rho) / 24.0) * (nu * nu)
        )
        * maturity
    )
    return (alpha / (fk_mid * denom_corr)) * z_over_xz * time_corr


def calibrate_sabr_smile(
    forward: float,
    maturity: float,
    strikes: Sequence[float],
    market_vols: Sequence[float],
    beta: float = 0.5,
) -> SABRCalibrationResult:
    """Calibrate SABR (alpha, rho, nu) for a fixed beta via Nelder-Mead simplex."""
    if len(strikes) != len(market_vols) or len(strikes) < 3:
        raise ValueError("Provide at least 3 (strike, market_vol) observations.")

    ks = [float(k) for k in strikes]
    vols = [float(v) for v in market_vols]

    # Estimate ATM vol for initial alpha guess
    atm_idx = min(range(len(ks)), key=lambda i: abs(ks[i] - forward))
    alpha0 = max(1e-4, vols[atm_idx] * (forward ** (1.0 - beta)))

    def _unpack(x: list[float]) -> SABRParams:
        # Unconstrained mapping to valid domain: alpha > 0, rho in (-0.99, 0.99), nu > 0
        alpha = math.exp(max(-10.0, min(6.0, x[0])))
        rho = 0.99 * math.tanh(x[1])
        nu = math.exp(max(-10.0, min(4.0, x[2])))
        return SABRParams(alpha=alpha, beta=beta, rho=rho, nu=nu)

    def _loss(x: list[float]) -> float:
        p = _unpack(x)
        err = 0.0
        for k, mv in zip(ks, vols):
            pred = sabr_implied_vol(forward, k, maturity, p)
            d = pred - mv
            err += d * d
        return err / len(ks)

    # Multi-start Nelder-Mead for reliable global fit
    starts = [
        [math.log(alpha0), -0.4, math.log(0.4)],
        [math.log(alpha0), 0.0, math.log(0.8)],
        [math.log(alpha0), -0.8, math.log(0.25)],
    ]
    best_x = starts[0]
    best_val = _loss(best_x)

    for s0 in starts:
        simplex = [
            s0[:],
            [s0[0] + 0.25, s0[1], s0[2]],
            [s0[0], s0[1] + 0.35, s0[2]],
            [s0[0], s0[1], s0[2] + 0.35],
        ]
        fvals = [_loss(v) for v in simplex]

        for _ in range(400):
            order = sorted(range(4), key=lambda i: fvals[i])
            simplex = [simplex[i] for i in order]
            fvals = [fvals[i] for i in order]
            if fvals[-1] - fvals[0] < 1e-14:
                break

            centroid = [sum(simplex[i][d] for i in range(3)) / 3.0 for d in range(3)]
            xr = [centroid[d] + (centroid[d] - simplex[3][d]) for d in range(3)]
            fr = _loss(xr)

            if fvals[0] <= fr < fvals[2]:
                simplex[3], fvals[3] = xr, fr
            elif fr < fvals[0]:
                xe = [centroid[d] + 2.0 * (xr[d] - centroid[d]) for d in range(3)]
                fe = _loss(xe)
                if fe < fr:
                    simplex[3], fvals[3] = xe, fe
                else:
                    simplex[3], fvals[3] = xr, fr
            else:
                xc = [centroid[d] + 0.5 * (simplex[3][d] - centroid[d]) for d in range(3)]
                fc = _loss(xc)
                if fc < fvals[3]:
                    simplex[3], fvals[3] = xc, fc
                else:
                    for i in range(1, 4):
                        simplex[i] = [simplex[0][d] + 0.5 * (simplex[i][d] - simplex[0][d]) for d in range(3)]
                        fvals[i] = _loss(simplex[i])

        if fvals[0] < best_val:
            best_val = fvals[0]
            best_x = simplex[0]

    fitted_params = _unpack(best_x)
    fitted_vols = [sabr_implied_vol(forward, k, maturity, fitted_params) for k in ks]
    sq_errs = [(fv - mv) ** 2 for fv, mv in zip(fitted_vols, vols)]
    abs_errs = [abs(fv - mv) for fv, mv in zip(fitted_vols, vols)]

    return SABRCalibrationResult(
        params=fitted_params,
        forward=forward,
        maturity=maturity,
        strikes=ks,
        market_vols=vols,
        fitted_vols=fitted_vols,
        rmse=math.sqrt(sum(sq_errs) / len(sq_errs)),
        max_abs_error=max(abs_errs),
    )
