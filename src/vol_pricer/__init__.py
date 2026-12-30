"""Stochastic Volatility Surface & Derivatives Pricing Engine."""

from .american import CRRResult, crr_binomial_price
from .black_scholes import BSMResult, bsm_price_and_greeks, implied_volatility
from .heston import (
    HestonMCResult,
    HestonParams,
    heston_european_price,
    heston_mc_price,
)
from .lm_studio import VolDeskBrief, build_vol_desk_prompt, generate_vol_desk_brief
from .report import generate_html_report
from .sabr import (
    SABRCalibrationResult,
    SABRParams,
    calibrate_sabr_smile,
    sabr_implied_vol,
)

__all__ = [
    "BSMResult",
    "bsm_price_and_greeks",
    "implied_volatility",
    "SABRParams",
    "SABRCalibrationResult",
    "sabr_implied_vol",
    "calibrate_sabr_smile",
    "HestonParams",
    "HestonMCResult",
    "heston_european_price",
    "heston_mc_price",
    "CRRResult",
    "crr_binomial_price",
    "VolDeskBrief",
    "build_vol_desk_prompt",
    "generate_vol_desk_brief",
    "generate_html_report",
]
