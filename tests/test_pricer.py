"""Unit tests for Stochastic Volatility Surface & Derivatives Pricer."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from vol_pricer import (
    HestonParams,
    SABRParams,
    bsm_price_and_greeks,
    build_vol_desk_prompt,
    calibrate_sabr_smile,
    crr_binomial_price,
    generate_html_report,
    generate_vol_desk_brief,
    heston_european_price,
    heston_mc_price,
    implied_volatility,
    sabr_implied_vol,
)
from vol_pricer.cli import main as cli_main


class TestVolPricer(unittest.TestCase):
    def test_put_call_parity_and_implied_vol(self) -> None:
        s, k, t, r, q, vol = 105.0, 100.0, 0.75, 0.04, 0.015, 0.28
        call = bsm_price_and_greeks(s, k, t, r, vol, dividend=q, option_type="call")
        put = bsm_price_and_greeks(s, k, t, r, vol, dividend=q, option_type="put")

        lhs = call.price - put.price
        rhs = s * math.exp(-q * t) - k * math.exp(-r * t)
        self.assertAlmostEqual(lhs, rhs, places=10)

        iv_call = implied_volatility(call.price, s, k, t, r, dividend=q, option_type="call")
        iv_put = implied_volatility(put.price, s, k, t, r, dividend=q, option_type="put")
        self.assertAlmostEqual(iv_call, vol, places=8)
        self.assertAlmostEqual(iv_put, vol, places=8)

    def test_bsm_greeks_vs_finite_differences(self) -> None:
        s, k, t, r, q, vol = 100.0, 102.0, 1.0, 0.05, 0.01, 0.25
        g = bsm_price_and_greeks(s, k, t, r, vol, dividend=q, option_type="call")

        ds = 1e-4
        up_s = bsm_price_and_greeks(s + ds, k, t, r, vol, dividend=q, option_type="call")
        dn_s = bsm_price_and_greeks(s - ds, k, t, r, vol, dividend=q, option_type="call")
        fd_delta = (up_s.price - dn_s.price) / (2.0 * ds)
        fd_gamma = (up_s.price - 2.0 * g.price + dn_s.price) / (ds * ds)

        dv = 1e-4
        up_v = bsm_price_and_greeks(s, k, t, r, vol + dv, dividend=q, option_type="call")
        dn_v = bsm_price_and_greeks(s, k, t, r, vol - dv, dividend=q, option_type="call")
        fd_vega = (up_v.price - dn_v.price) / (2.0 * dv)
        fd_volga = (up_v.vega - dn_v.vega) / (2.0 * dv)
        fd_vanna = (up_v.delta - dn_v.delta) / (2.0 * dv)

        self.assertAlmostEqual(g.delta, fd_delta, places=5)
        self.assertAlmostEqual(g.gamma, fd_gamma, places=5)
        self.assertAlmostEqual(g.vega, fd_vega, places=5)
        self.assertAlmostEqual(g.volga, fd_volga, places=4)
        self.assertAlmostEqual(g.vanna, fd_vanna, places=4)

    def test_sabr_calibration_recovery(self) -> None:
        forward, maturity = 105.0, 1.0
        strikes = [80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0, 130.0]
        true_p = SABRParams(alpha=2.0, beta=0.5, rho=-0.6, nu=0.45)
        mkt = [sabr_implied_vol(forward, k, maturity, true_p) for k in strikes]

        cal = calibrate_sabr_smile(forward, maturity, strikes, mkt, beta=0.5)
        self.assertLess(cal.rmse, 1e-4)
        self.assertAlmostEqual(cal.params.alpha, true_p.alpha, places=2)
        self.assertAlmostEqual(cal.params.rho, true_p.rho, places=2)
        self.assertAlmostEqual(cal.params.nu, true_p.nu, places=2)

    def test_heston_bsm_limit_and_mc_agreement(self) -> None:
        s, k, t, r, vol = 100.0, 100.0, 1.0, 0.04, 0.20
        bsm = bsm_price_and_greeks(s, k, t, r, vol, option_type="call").price
        # Zero vol-of-vol limit must match BSM
        hp_bsm = HestonParams(v0=vol ** 2, kappa=2.0, theta=vol ** 2, sigma_v=0.0, rho=0.0)
        h_bsm = heston_european_price(s, k, t, r, hp_bsm, option_type="call")
        self.assertAlmostEqual(h_bsm, bsm, places=3)

        # Stochastic vol: analytical vs Antithetic MC within 3 SE
        hp = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma_v=0.30, rho=-0.65)
        h_ana = heston_european_price(s, k, t, r, hp, option_type="call")
        h_mc = heston_mc_price(s, k, t, r, hp, option_type="call", n_paths=6000, n_steps=80, seed=7)
        self.assertLess(abs(h_ana - h_mc.price), 3.0 * h_mc.std_error + 0.05)

    def test_crr_american_put_and_report(self) -> None:
        crr = crr_binomial_price(100.0, 105.0, 1.0, 0.05, 0.25, option_type="put", steps=500)
        bsm_put = bsm_price_and_greeks(100.0, 105.0, 1.0, 0.05, 0.25, option_type="put").price
        self.assertAlmostEqual(crr.european_price, bsm_put, delta=0.01)
        self.assertGreater(crr.american_price, crr.european_price)
        self.assertGreater(crr.early_exercise_premium, 0.0)

        forward = 105.0
        strikes = [85.0, 95.0, 105.0, 115.0, 125.0]
        true_p = SABRParams(alpha=2.0, beta=0.5, rho=-0.5, nu=0.4)
        mkt = [sabr_implied_vol(forward, k, 1.0, true_p) for k in strikes]
        cal = calibrate_sabr_smile(forward, 1.0, strikes, mkt, beta=0.5)
        bsm_call = bsm_price_and_greeks(100.0, 100.0, 1.0, 0.05, 0.25, option_type="call")
        hp = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma_v=0.3, rho=-0.6)
        h_ana = heston_european_price(100.0, 100.0, 1.0, 0.05, hp)
        h_mc = heston_mc_price(100.0, 100.0, 1.0, 0.05, hp, n_paths=1000, n_steps=40, seed=1)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "vol_report.html"
            html_doc = generate_html_report(cal, bsm_call, h_ana, h_mc, crr, output_path=out)
            self.assertTrue(out.exists())
            self.assertIn("<svg", html_doc)

    def test_merton_no_early_exercise_call_and_greek_bounds(self) -> None:
        # Non-dividend American call must equal European call (Merton theorem)
        crr_call = crr_binomial_price(100.0, 95.0, 1.0, 0.05, 0.25, dividend=0.0, option_type="call", steps=300)
        self.assertAlmostEqual(crr_call.american_price, crr_call.european_price, places=8)
        self.assertAlmostEqual(crr_call.early_exercise_premium, 0.0, places=8)

        # Delta bounds and positivity of gamma/vega across moneyness
        itm_call = bsm_price_and_greeks(130.0, 100.0, 0.5, 0.04, 0.22, option_type="call")
        otm_put = bsm_price_and_greeks(130.0, 100.0, 0.5, 0.04, 0.22, option_type="put")
        self.assertTrue(0.85 < itm_call.delta < 1.0)
        self.assertTrue(-0.15 < otm_put.delta < 0.0)
        self.assertGreater(itm_call.gamma, 0.0)
        self.assertGreater(itm_call.vega, 0.0)

    def test_lm_studio_vol_desk_brief_live_mock(self) -> None:
        forward = 104.6
        strikes = [85.0, 95.0, 105.0, 115.0, 125.0]
        true_p = SABRParams(alpha=2.0, beta=0.5, rho=-0.55, nu=0.45)
        mkt = [sabr_implied_vol(forward, k, 1.0, true_p) for k in strikes]
        cal = calibrate_sabr_smile(forward, 1.0, strikes, mkt, beta=0.5)
        bsm_call = bsm_price_and_greeks(100.0, 100.0, 1.0, 0.045, 0.22, option_type="call")
        hp = HestonParams(v0=0.0484, kappa=2.0, theta=0.0484, sigma_v=0.35, rho=-0.7)
        h_ana = heston_european_price(100.0, 100.0, 1.0, 0.045, hp)
        h_mc = heston_mc_price(100.0, 100.0, 1.0, 0.045, hp, n_paths=600, n_steps=40, seed=1)
        crr = crr_binomial_price(100.0, 100.0, 1.0, 0.045, 0.22, option_type="put", steps=100)

        prompt = build_vol_desk_prompt(bsm_call, cal, hp, h_ana, h_mc, crr)
        self.assertIn("Feller Ratio", prompt)
        fake_resp = MagicMock()
        fake_resp.read.return_value = json.dumps(
            {
                "model": "qwen2.5-7b-instruct",
                "choices": [{"message": {"content": "- Hedge negative Vanna across spot-vol rallies."}}],
            }
        ).encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        with patch("urllib.request.urlopen", return_value=fake_resp):
            brief = generate_vol_desk_brief(bsm_call, cal, hp, h_ana, h_mc, crr, model="qwen2.5-7b-instruct")
        self.assertEqual(brief.source, "lm_studio")
        self.assertIn("Vanna", brief.brief_markdown)

    def test_lm_studio_vol_desk_brief_offline_fallback(self) -> None:
        forward = 104.6
        strikes = [85.0, 95.0, 105.0, 115.0, 125.0]
        true_p = SABRParams(alpha=2.0, beta=0.5, rho=-0.55, nu=0.45)
        mkt = [sabr_implied_vol(forward, k, 1.0, true_p) for k in strikes]
        cal = calibrate_sabr_smile(forward, 1.0, strikes, mkt, beta=0.5)
        bsm_call = bsm_price_and_greeks(100.0, 100.0, 1.0, 0.045, 0.22, option_type="call")
        hp = HestonParams(v0=0.0484, kappa=2.0, theta=0.0484, sigma_v=0.35, rho=-0.7)
        h_ana = heston_european_price(100.0, 100.0, 1.0, 0.045, hp)
        h_mc = heston_mc_price(100.0, 100.0, 1.0, 0.045, hp, n_paths=600, n_steps=40, seed=1)
        crr = crr_binomial_price(100.0, 100.0, 1.0, 0.045, 0.22, option_type="put", steps=100)
        with patch("urllib.request.urlopen", side_effect=OSError("connection refused")):
            brief = generate_vol_desk_brief(bsm_call, cal, hp, h_ana, h_mc, crr)
        self.assertEqual(brief.source, "offline_fallback")
        self.assertIn("SABR Smile Fit", brief.brief_markdown)

    def test_cli_with_lm_studio_flag_fallback(self) -> None:
        buf = io.StringIO()
        with patch("urllib.request.urlopen", side_effect=OSError("offline")), patch("sys.stdout", buf):
            rc = cli_main(["--mc-paths", "600", "--lm-studio"])
        self.assertEqual(rc, 0)
        self.assertIn("Vol Desk Brief [offline_fallback", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
