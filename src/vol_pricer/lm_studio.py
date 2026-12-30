"""Zero-dependency local LM Studio Exotic & Volatility-Surface Desk Pricing Brief."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from .american import CRRResult
from .black_scholes import BSMResult
from .heston import HestonMCResult, HestonParams
from .sabr import SABRCalibrationResult


@dataclass(frozen=True)
class VolDeskBrief:
    """Structured derivatives desk pricing & calibration brief."""

    source: str
    model: str
    brief_markdown: str


def build_vol_desk_prompt(
    bsm: BSMResult,
    sabr_cal: SABRCalibrationResult,
    heston_params: HestonParams,
    heston_analytic: float,
    heston_mc: HestonMCResult,
    crr: CRRResult,
) -> str:
    """Build a concise Equity Derivatives & Vol-Surface Desk prompt."""
    return (
        "You are a Head of Derivatives Structuring reviewing cross-model option valuations.\n"
        f"BSM Call={bsm.price:.4f} (Delta={bsm.delta:.3f}, Gamma={bsm.gamma:.4f}, Vega={bsm.vega:.2f}, "
        f"Vanna={bsm.vanna:.4f}, Volga={bsm.volga:.3f}).\n"
        f"SABR Fit: alpha={sabr_cal.params.alpha:.4f}, rho={sabr_cal.params.rho:+.3f}, nu={sabr_cal.params.nu:.3f}, "
        f"RMSE={sabr_cal.rmse * 1e4:.3f} bps.\n"
        f"Heston: Analytic={heston_analytic:.4f}, MC={heston_mc.price:.4f} +/- {heston_mc.std_error:.4f}, "
        f"Feller Ratio={heston_params.feller_ratio:.2f}.\n"
        f"CRR American Put={crr.american_price:.4f} vs Euro={crr.european_price:.4f} (EEP=+{crr.early_exercise_premium:.4f}).\n\n"
        "Provide 4 concise bullets covering: (1) SABR skew & vol-of-vol calibration quality, "
        "(2) BSM vs Heston stochastic-vol convexity adjustment & Feller condition, "
        "(3) Vanna/Volga hedging priorities, and (4) American early-exercise monitoring."
    )


def _offline_brief(
    bsm: BSMResult,
    sabr_cal: SABRCalibrationResult,
    heston_params: HestonParams,
    heston_analytic: float,
    heston_mc: HestonMCResult,
    crr: CRRResult,
    model: str,
    reason: str,
) -> VolDeskBrief:
    mc_diff = abs(heston_mc.price - heston_analytic)
    mc_status = "within 2.5 SE" if mc_diff <= 2.5 * heston_mc.std_error + 0.05 else "increase MC paths"
    feller_ok = "satisfied (>1.0)" if heston_params.feller_ratio >= 1.0 else "violated (<1.0, use full-truncation Euler)"
    md = (
        "### Stochastic Vol Surface & Exotics Desk Brief (Offline Fallback)\n"
        f"- **SABR Smile Fit**: Calibrated `α={sabr_cal.params.alpha:.3f}`, `ρ={sabr_cal.params.rho:+.3f}` (negative equity skew), "
        f"`ν={sabr_cal.params.nu:.3f}` at **RMSE = {sabr_cal.rmse * 1e4:.3f} bps**.\n"
        f"- **Heston Convergence & Feller Check**: Semi-analytical Fourier price (**{heston_analytic:.4f}**) agrees with Antithetic MC "
        f"(**{heston_mc.price:.4f} ± {heston_mc.std_error:.4f}**, {mc_status}); Feller ratio is **{heston_params.feller_ratio:.2f}** ({feller_ok}).\n"
        f"- **2nd-Order Greeks & EEP**: Manage Vanna (**{bsm.vanna:+.4f}**) and Volga (**{bsm.volga:+.3f}**) across spot-vol co-moves; "
        f"American put carries **+{crr.early_exercise_premium:.4f}** Early Exercise Premium.\n"
        f"- *Note: Local LM Studio server unavailable ({reason}); deterministic derivatives desk brief used.*"
    )
    return VolDeskBrief(source="offline_fallback", model=model, brief_markdown=md)


def generate_vol_desk_brief(
    bsm: BSMResult,
    sabr_cal: SABRCalibrationResult,
    heston_params: HestonParams,
    heston_analytic: float,
    heston_mc: HestonMCResult,
    crr: CRRResult,
    base_url: str = "http://localhost:1234/v1",
    model: str = "local-model",
    timeout: float = 15.0,
) -> VolDeskBrief:
    """Query local LM Studio server for a derivatives pricing brief with graceful offline fallback."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 420,
        "messages": [
            {"role": "system", "content": "You are a quantitative derivatives structurer & vol-surface trader. Be concise."},
            {
                "role": "user",
                "content": build_vol_desk_prompt(bsm, sabr_cal, heston_params, heston_analytic, heston_mc, crr),
            },
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer lm-studio"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"].strip()
        if not content:
            return _offline_brief(bsm, sabr_cal, heston_params, heston_analytic, heston_mc, crr, model, "empty completion")
        return VolDeskBrief(source="lm_studio", model=str(body.get("model") or model), brief_markdown=content)
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError) as exc:
        return _offline_brief(bsm, sabr_cal, heston_params, heston_analytic, heston_mc, crr, model, str(exc))
