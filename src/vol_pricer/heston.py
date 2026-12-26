"""Heston (1993) stochastic volatility pricing: semi-analytical Fourier + Antithetic MC."""

from __future__ import annotations

import cmath
import math
import random
from dataclasses import dataclass
from typing import Literal

OptionType = Literal["call", "put"]
ExoticType = Literal["european", "asian", "up_and_out", "down_and_out"]


@dataclass(frozen=True)
class HestonParams:
    """Parameters of the Heston (1993) stochastic variance model."""

    v0: float      # Initial variance
    kappa: float   # Mean-reversion speed
    theta: float   # Long-run variance
    sigma_v: float # Volatility of variance (vol-of-vol)
    rho: float     # Spot-variance Brownian correlation

    @property
    def feller_ratio(self) -> float:
        """2*kappa*theta / sigma_v^2; >= 1 guarantees strictly positive variance."""
        if self.sigma_v <= 0:
            return float("inf")
        return (2.0 * self.kappa * self.theta) / (self.sigma_v ** 2)


@dataclass(frozen=True)
class HestonMCResult:
    """Monte Carlo pricing result with standard error."""

    price: float
    std_error: float
    n_paths: int
    exotic_type: ExoticType


def _heston_char_fn(
    u: complex,
    spot: float,
    maturity: float,
    rate: float,
    dividend: float,
    params: HestonParams,
) -> complex:
    """Albrecher et al. (2007) numerically stable Heston characteristic function."""
    i = 1j
    x0 = math.log(spot)
    kappa, theta, sigma, rho, v0 = (
        params.kappa,
        params.theta,
        params.sigma_v,
        params.rho,
        params.v0,
    )
    if sigma < 1e-10:
        # Degenerate deterministic variance limit (recovers Black-Scholes)
        if kappa > 1e-10:
            avg_v = theta + (v0 - theta) * (1.0 - math.exp(-kappa * maturity)) / (kappa * maturity)
        else:
            avg_v = v0
        return cmath.exp(
            i * u * (x0 + (rate - dividend - 0.5 * avg_v) * maturity)
            - 0.5 * u * u * avg_v * maturity
        )

    b = kappa - rho * sigma * i * u
    d = cmath.sqrt(b * b + (sigma * sigma) * (i * u + u * u))
    g = (b - d) / (b + d)
    exp_dt = cmath.exp(-d * maturity)
    c_term = (
        i * u * (rate - dividend) * maturity
        + (kappa * theta / (sigma * sigma))
        * ((b - d) * maturity - 2.0 * cmath.log((1.0 - g * exp_dt) / (1.0 - g)))
    )
    d_term = ((b - d) / (sigma * sigma)) * ((1.0 - exp_dt) / (1.0 - g * exp_dt))
    return cmath.exp(c_term + d_term * v0 + i * u * x0)


def heston_european_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    params: HestonParams,
    dividend: float = 0.0,
    option_type: OptionType = "call",
    n_steps: int = 240,
    u_max: float = 80.0,
) -> float:
    """Semi-analytical Heston European option price via composite Simpson quadrature."""
    if n_steps % 2 == 1:
        n_steps += 1
    du = u_max / n_steps
    log_k = math.log(strike)
    df_r = math.exp(-rate * maturity)
    df_q = math.exp(-dividend * maturity)
    phi_minus_i = _heston_char_fn(-1j, spot, maturity, rate, dividend, params)

    def integrand_p1(u: float) -> float:
        phi = _heston_char_fn(u - 1j, spot, maturity, rate, dividend, params)
        val = cmath.exp(-1j * u * log_k) * phi / (1j * u * phi_minus_i)
        return val.real

    def integrand_p2(u: float) -> float:
        phi = _heston_char_fn(u, spot, maturity, rate, dividend, params)
        val = cmath.exp(-1j * u * log_k) * phi / (1j * u)
        return val.real

    int1 = 0.0
    int2 = 0.0
    eps = 1e-6
    for idx in range(n_steps + 1):
        u = eps if idx == 0 else idx * du
        weight = 1.0 if idx in (0, n_steps) else (4.0 if idx % 2 == 1 else 2.0)
        int1 += weight * integrand_p1(u)
        int2 += weight * integrand_p2(u)

    p1 = 0.5 + (du / (3.0 * math.pi)) * int1
    p2 = 0.5 + (du / (3.0 * math.pi)) * int2
    call_price = spot * df_q * p1 - strike * df_r * p2
    if option_type == "call":
        return max(0.0, call_price)
    # Put-call parity
    put_price = call_price - spot * df_q + strike * df_r
    return max(0.0, put_price)


def heston_mc_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    params: HestonParams,
    dividend: float = 0.0,
    option_type: OptionType = "call",
    exotic_type: ExoticType = "european",
    barrier: float | None = None,
    n_paths: int = 10_000,
    n_steps: int = 100,
    seed: int = 42,
) -> HestonMCResult:
    """Antithetic Full-Truncation Euler Monte Carlo pricer under Heston dynamics."""
    rng = random.Random(seed)
    half_paths = max(1, n_paths // 2)
    dt = maturity / n_steps
    sqrt_dt = math.sqrt(dt)
    df = math.exp(-rate * maturity)
    rho = params.rho
    rho_perp = math.sqrt(max(0.0, 1.0 - rho * rho))

    pair_payoffs: list[float] = []
    for _ in range(half_paths):
        z1_list = [rng.gauss(0.0, 1.0) for _ in range(n_steps)]
        z2_list = [rng.gauss(0.0, 1.0) for _ in range(n_steps)]

        pair_sum = 0.0
        for sign in (1.0, -1.0):
            s = spot
            v = params.v0
            s_sum = 0.0
            knocked_out = False

            for t in range(n_steps):
                z1 = sign * z1_list[t]
                z2 = sign * z2_list[t]
                w_s = z1
                w_v = rho * z1 + rho_perp * z2

                v_pos = max(v, 0.0)
                sqrt_v = math.sqrt(v_pos)
                s *= math.exp((rate - dividend - 0.5 * v_pos) * dt + sqrt_v * sqrt_dt * w_s)
                v = v + params.kappa * (params.theta - v_pos) * dt + params.sigma_v * sqrt_v * sqrt_dt * w_v

                s_sum += s
                if barrier is not None:
                    if exotic_type == "up_and_out" and s >= barrier:
                        knocked_out = True
                    elif exotic_type == "down_and_out" and s <= barrier:
                        knocked_out = True

            if knocked_out:
                payoff = 0.0
            else:
                ref_price = (s_sum / n_steps) if exotic_type == "asian" else s
                payoff = (
                    max(0.0, ref_price - strike)
                    if option_type == "call"
                    else max(0.0, strike - ref_price)
                )
            pair_sum += df * payoff

        pair_payoffs.append(0.5 * pair_sum)

    mean = sum(pair_payoffs) / len(pair_payoffs)
    var = sum((x - mean) ** 2 for x in pair_payoffs) / max(1, len(pair_payoffs) - 1)
    se = math.sqrt(max(0.0, var) / len(pair_payoffs))
    return HestonMCResult(
        price=mean,
        std_error=se,
        n_paths=half_paths * 2,
        exotic_type=exotic_type,
    )
