"""Cox-Ross-Rubinstein (CRR) binomial lattice for American & European options."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class CRRResult:
    """CRR binomial option valuation with early-exercise premium decomposition."""

    american_price: float
    european_price: float
    early_exercise_premium: float
    delta: float
    steps: int


def crr_binomial_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    option_type: OptionType = "put",
    steps: int = 200,
) -> CRRResult:
    """Price American and European options on a recombining CRR binomial lattice."""
    if steps < 2:
        raise ValueError("steps must be >= 2.")
    dt = maturity / steps
    u = math.exp(vol * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-rate * dt)
    p = (math.exp((rate - dividend) * dt) - d) / (u - d)
    if not (0.0 < p < 1.0):
        raise ValueError("Risk-neutral probability out of (0, 1); increase steps.")

    def payoff(s: float) -> float:
        return max(0.0, s - strike) if option_type == "call" else max(0.0, strike - s)

    # Terminal payoffs
    am = [payoff(spot * (u ** j) * (d ** (steps - j))) for j in range(steps + 1)]
    eu = am[:]

    delta = 0.0
    for step in range(steps - 1, -1, -1):
        next_am: list[float] = []
        next_eu: list[float] = []
        for j in range(step + 1):
            cont_am = disc * (p * am[j + 1] + (1.0 - p) * am[j])
            cont_eu = disc * (p * eu[j + 1] + (1.0 - p) * eu[j])
            s_node = spot * (u ** j) * (d ** (step - j))
            next_am.append(max(cont_am, payoff(s_node)))
            next_eu.append(cont_eu)
        if step == 0:
            delta = (am[1] - am[0]) / (spot * (u - d))
        am = next_am
        eu = next_eu

    return CRRResult(
        american_price=am[0],
        european_price=eu[0],
        early_exercise_premium=max(0.0, am[0] - eu[0]),
        delta=delta,
        steps=steps,
    )
