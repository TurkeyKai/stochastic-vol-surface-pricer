"""Black-Scholes-Merton pricing, 1st/2nd-order Greeks, and implied volatility solver."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

OptionType = Literal["call", "put"]

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)


def norm_pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


@dataclass(frozen=True)
class BSMResult:
    """Analytical Black-Scholes-Merton price and Greeks."""

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    vanna: float
    volga: float


def bsm_price_and_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    option_type: OptionType = "call",
) -> BSMResult:
    """Compute BSM option price and 1st & 2nd order Greeks.

    Vega is dV/dsigma (per 1.0 volatility unit), Theta is dV/dt (per year),
    Vanna is d2V/(dS dsigma), and Volga (Vomma) is d2V/dsigma^2.
    """
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive.")
    if maturity <= 0:
        intrinsic = max(0.0, spot - strike) if option_type == "call" else max(0.0, strike - spot)
        delta = (1.0 if spot > strike else 0.0) if option_type == "call" else (-1.0 if spot < strike else 0.0)
        return BSMResult(intrinsic, delta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if vol <= 0:
        raise ValueError("vol must be positive.")

    sqrt_t = math.sqrt(maturity)
    d1 = (math.log(spot / strike) + (rate - dividend + 0.5 * vol * vol) * maturity) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t

    df_r = math.exp(-rate * maturity)
    df_q = math.exp(-dividend * maturity)
    pdf_d1 = norm_pdf(d1)

    if option_type == "call":
        nd1 = norm_cdf(d1)
        nd2 = norm_cdf(d2)
        price = spot * df_q * nd1 - strike * df_r * nd2
        delta = df_q * nd1
        theta = (
            -(spot * df_q * pdf_d1 * vol) / (2.0 * sqrt_t)
            - rate * strike * df_r * nd2
            + dividend * spot * df_q * nd1
        )
        rho = strike * maturity * df_r * nd2
    elif option_type == "put":
        n_md1 = norm_cdf(-d1)
        n_md2 = norm_cdf(-d2)
        price = strike * df_r * n_md2 - spot * df_q * n_md1
        delta = -df_q * n_md1
        theta = (
            -(spot * df_q * pdf_d1 * vol) / (2.0 * sqrt_t)
            + rate * strike * df_r * n_md2
            - dividend * spot * df_q * n_md1
        )
        rho = -strike * maturity * df_r * n_md2
    else:
        raise ValueError(f"Unsupported option_type: {option_type}")

    gamma = (df_q * pdf_d1) / (spot * vol * sqrt_t)
    vega = spot * df_q * pdf_d1 * sqrt_t
    vanna = -df_q * pdf_d1 * (d2 / vol)
    volga = vega * (d1 * d2 / vol)

    return BSMResult(
        price=price,
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
        rho=rho,
        vanna=vanna,
        volga=volga,
    )


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float = 0.0,
    option_type: OptionType = "call",
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """Solve for Black-Scholes implied volatility using safeguarded Newton-Raphson."""
    if maturity <= 0:
        raise ValueError("maturity must be positive to solve implied volatility.")

    df_r = math.exp(-rate * maturity)
    df_q = math.exp(-dividend * maturity)
    intrinsic = (
        max(0.0, spot * df_q - strike * df_r)
        if option_type == "call"
        else max(0.0, strike * df_r - spot * df_q)
    )
    if market_price < intrinsic - 1e-12:
        raise ValueError("Market price is below no-arbitrage lower bound.")

    lo, hi = 1e-6, 5.0
    sigma = 0.25

    for _ in range(max_iter):
        res = bsm_price_and_greeks(spot, strike, maturity, rate, sigma, dividend, option_type)
        diff = res.price - market_price
        if abs(diff) < tol:
            return sigma

        if diff > 0:
            hi = sigma
        else:
            lo = sigma

        if res.vega > 1e-10:
            candidate = sigma - diff / res.vega
            if lo < candidate < hi:
                sigma = candidate
                continue
        sigma = 0.5 * (lo + hi)

    return sigma
