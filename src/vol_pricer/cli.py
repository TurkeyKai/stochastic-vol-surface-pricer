"""CLI entrypoint for the Stochastic Volatility Surface & Derivatives Pricer."""

from __future__ import annotations

import argparse
from typing import Sequence

from .american import crr_binomial_price
from .black_scholes import bsm_price_and_greeks
from .heston import HestonParams, heston_european_price, heston_mc_price
from .lm_studio import generate_vol_desk_brief
from .report import generate_html_report
from .sabr import SABRParams, calibrate_sabr_smile, sabr_implied_vol


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vol-pricer",
        description="Derivatives pricing & stochastic volatility calibration CLI.",
    )
    parser.add_argument("--spot", type=float, default=100.0)
    parser.add_argument("--strike", type=float, default=100.0)
    parser.add_argument("--maturity", type=float, default=1.0)
    parser.add_argument("--rate", type=float, default=0.045)
    parser.add_argument("--vol", type=float, default=0.22)
    parser.add_argument("--mc-paths", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=str, default=None)
    parser.add_argument("--lm-studio", action="store_true", help="Generate Vol-Surface Desk Brief via local LM Studio")
    parser.add_argument("--lm-studio-url", type=str, default="http://localhost:1234/v1")
    parser.add_argument("--model", type=str, default="local-model")
    args = parser.parse_args(argv)

    bsm = bsm_price_and_greeks(args.spot, args.strike, args.maturity, args.rate, args.vol, option_type="call")
    print(f"=== Black-Scholes-Merton (S={args.spot}, K={args.strike}, T={args.maturity}y, r={args.rate:.2%}, vol={args.vol:.2%}) ===")
    print(
        f"Call={bsm.price:.4f} | Delta={bsm.delta:.4f} | Gamma={bsm.gamma:.4f} | "
        f"Vega={bsm.vega:.4f} | Theta={bsm.theta:.4f} | Vanna={bsm.vanna:.4f} | Volga={bsm.volga:.4f}"
    )

    # Market smile generated with equity-skew SABR ground truth
    forward = args.spot * (2.718281828459045 ** (args.rate * args.maturity))
    strikes = [75.0, 80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0, 125.0]
    true_sabr = SABRParams(alpha=2.2, beta=0.5, rho=-0.65, nu=0.55)
    market_vols = [sabr_implied_vol(forward, k, args.maturity, true_sabr) for k in strikes]
    cal = calibrate_sabr_smile(forward, args.maturity, strikes, market_vols, beta=0.5)
    print(
        f"SABR Calibration  : alpha={cal.params.alpha:.4f}, rho={cal.params.rho:+.4f}, "
        f"nu={cal.params.nu:.4f} (RMSE={cal.rmse * 1e4:.3f} bps)"
    )

    hp = HestonParams(v0=args.vol ** 2, kappa=2.0, theta=args.vol ** 2, sigma_v=0.35, rho=-0.70)
    h_analytic = heston_european_price(args.spot, args.strike, args.maturity, args.rate, hp, option_type="call")
    h_mc = heston_mc_price(
        args.spot, args.strike, args.maturity, args.rate, hp,
        option_type="call", exotic_type="european", n_paths=args.mc_paths, seed=args.seed,
    )
    h_asian = heston_mc_price(
        args.spot, args.strike, args.maturity, args.rate, hp,
        option_type="call", exotic_type="asian", n_paths=args.mc_paths, seed=args.seed,
    )
    crr = crr_binomial_price(args.spot, args.strike, args.maturity, args.rate, args.vol, option_type="put", steps=200)

    print(f"Heston Analytic   : {h_analytic:.4f} (Feller ratio={hp.feller_ratio:.2f})")
    print(f"Heston MC Euro    : {h_mc.price:.4f} +/- {h_mc.std_error:.4f} ({h_mc.n_paths} paths)")
    print(f"Heston MC Asian   : {h_asian.price:.4f} +/- {h_asian.std_error:.4f}")
    print(f"CRR American Put  : {crr.american_price:.4f} (European={crr.european_price:.4f}, EEP=+{crr.early_exercise_premium:.4f})")

    if args.lm_studio:
        brief = generate_vol_desk_brief(bsm, cal, hp, h_analytic, h_mc, crr, base_url=args.lm_studio_url, model=args.model)
        print(f"\n--- Vol Desk Brief [{brief.source} / {brief.model}] ---")
        print(brief.brief_markdown)

    if args.report:
        generate_html_report(cal, bsm, h_analytic, h_mc, crr, output_path=args.report)
        print(f"Saved HTML report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
