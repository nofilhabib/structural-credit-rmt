from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.optimize import root
from scipy.stats import norm

import structural_credit as sc
from structural_credit.pipeline import (
    align_point_in_time_panel,
    assert_no_lookahead,
    christoffersen_cc_test,
    deflated_sharpe_ratio,
    factor_attribution_nw,
    kupiec_pof_test,
    newey_west_tstat,
    run_rmt_var_calibration_backtest,
)


def _scipy_merton_ref(e0: float, sigma_e: float, d: float, r: float, t: float) -> tuple[float, float]:
    delta = d / e0
    ln_delta = math.log(delta)
    sqrt_t = math.sqrt(t)
    disc_delta = delta * math.exp(-r * t)

    def fun(x: np.ndarray) -> np.ndarray:
        v = math.exp(x[0])
        sig = math.exp(x[1])
        d1 = (x[0] - ln_delta + (r + 0.5 * sig * sig) * t) / (sig * sqrt_t)
        d2 = d1 - sig * sqrt_t
        return np.array([v * norm.cdf(d1) - disc_delta * norm.cdf(d2) - 1.0, v * sig * norm.cdf(d1) - sigma_e])

    x0 = np.array([math.log((e0 + d) / e0), math.log(sigma_e * e0 / (e0 + d))])
    res = root(fun, x0, method="hybr", tol=1e-13)
    return e0 * math.exp(float(res.x[0])), math.exp(float(res.x[1]))


def test_merton_and_black_cox_parity_against_scipy() -> None:
    rng = np.random.default_rng(7)
    for _ in range(25):
        e0 = float(rng.uniform(1e9, 3e12))
        sigma_e = float(rng.uniform(0.16, 0.75))
        d = float(e0 * rng.uniform(0.05, 1.30))
        r = float(rng.uniform(0.01, 0.06))
        t = float(rng.choice([0.25, 1.0, 3.0, 5.0]))

        cpp = sc.solve_merton(e0, sigma_e, d, r, t)
        ref_v0, ref_sv = _scipy_merton_ref(e0, sigma_e, d, r, t)

        assert cpp.solver_converged
        assert abs(cpp.v0 - ref_v0) / ref_v0 < 1e-10
        assert abs(cpp.sigma_v - ref_sv) / ref_sv < 1e-10
        assert cpp.black_cox.pd_fp_rn >= cpp.pd_risk_neutral


def test_zero_copy_batch_panel_parity() -> None:
    rng = np.random.default_rng(99)
    n = 10000
    e0 = rng.uniform(5e9, 5e11, size=n).astype(np.float64)
    se = rng.uniform(0.18, 0.65, size=n).astype(np.float64)
    d = (e0 * rng.uniform(0.05, 1.25, size=n)).astype(np.float64)
    r = rng.uniform(0.015, 0.055, size=n).astype(np.float64)
    t = np.full(n, 1.0, dtype=np.float64)

    out = sc.solve_panel_batch(e0, se, d, r, t, compute_black_cox=True)
    assert out["v0"].shape == (n,)
    assert np.all(out["converged"])

    for idx in range(0, n, 251):
        single = sc.solve_merton(float(e0[idx]), float(se[idx]), float(d[idx]), float(r[idx]), float(t[idx]))
        assert abs(out["v0"][idx] - single.v0) / single.v0 < 1e-12
        assert abs(out["sigma_v"][idx] - single.sigma_v) / single.sigma_v < 1e-12
        assert abs(out["black_cox_pd_rn"][idx] - single.black_cox.pd_fp_rn) <= 1e-12


def test_rmt_denoiser_properties_python() -> None:
    rng = np.random.default_rng(2025)
    n, t_obs = 60, 120
    loadings = rng.normal(0.0, 0.45, size=(n, 2))
    true_cov = loadings @ loadings.T + np.eye(n) * 0.5
    sd = np.sqrt(np.diag(true_cov))
    true_corr = true_cov / np.outer(sd, sd)

    chol = np.linalg.cholesky(true_corr)
    samples = rng.standard_normal((t_obs, n)) @ chol.T
    sample_corr = np.corrcoef(samples, rowvar=False)

    res = sc.denoise_correlation_rmt(np.ascontiguousarray(sample_corr), t_obs)
    assert res.num_signal_modes >= 1
    assert res.denoised_corr.shape == (n, n)
    assert np.allclose(np.diag(res.denoised_corr), 1.0, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(res.denoised_corr) > 0.0)
    assert np.linalg.norm(res.denoised_corr - true_corr) < np.linalg.norm(sample_corr - true_corr)


def test_copula_sim_properties_python() -> None:
    m = 25
    notionals = np.full(m, 5e6, dtype=np.float64)
    recoveries = np.full(m, 0.40, dtype=np.float64)
    pds = np.full(m, 0.015, dtype=np.float64)
    corr = np.full((m, m), 0.35, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)

    res_g = sc.simulate_copula_var(
        notionals, recoveries, pds, corr, copula="gaussian", sampling="is", num_trials=15000, seed=42
    )
    res_t = sc.simulate_copula_var(
        notionals, recoveries, pds, corr, copula="student_t", sampling="is", num_trials=15000, t_df=4.0, seed=42
    )
    exact_el = float(np.sum(notionals * (1.0 - recoveries) * pds))
    assert abs(res_g.expected_loss - exact_el) / exact_el < 0.05
    assert abs(res_t.expected_loss - exact_el) / exact_el < 0.05
    assert res_t.es_99 > res_g.es_99
    assert abs(np.sum(res_t.component_es_99) - res_t.es_99) / res_t.es_99 < 1e-9


def test_pit_aligner_zero_lookahead() -> None:
    dates = pd.bdate_range("2024-01-02", "2024-06-28")
    prices_df = pd.DataFrame(
        {
            "ticker": "TEST",
            "date": dates,
            "price": np.linspace(100.0, 110.0, len(dates)),
            "market_cap": np.linspace(100e9, 110e9, len(dates)),
        }
    )
    # Q4 2023 ends 2023-12-31 -> +45d = 2024-02-14
    # Q1 2024 ends 2024-03-31 -> +45d = 2024-05-15 (must NOT appear on 2024-05-14!)
    bs_df = pd.DataFrame(
        {
            "ticker": ["TEST", "TEST"],
            "period_end": [pd.Timestamp("2023-12-31"), pd.Timestamp("2024-03-31")],
            "short_term_debt": [10e9, 25e9],
            "long_term_debt": [20e9, 50e9],
        }
    )
    rates_df = pd.DataFrame({"date": dates, "risk_free_rate": 0.04})

    aligned = align_point_in_time_panel(
        prices_df, bs_df, rates_df, filing_lag_days=45, vol_window=30, min_vol_periods=10
    )
    assert_no_lookahead(aligned, filing_lag_days=45)

    may_14 = aligned[aligned["date"] == pd.Timestamp("2024-05-14")].iloc[0]
    may_15 = aligned[aligned["date"] == pd.Timestamp("2024-05-15")].iloc[0]
    assert may_14["default_point"] == pytest.approx(20e9)
    assert may_15["default_point"] == pytest.approx(50e9)


def test_kupiec_christoffersen_newey_west_and_dsr() -> None:
    # 1. Exact 1% breach rate over 1000 obs => Kupiec LR = 0, p = 1.0
    v_exact = np.zeros(1000, dtype=int)
    v_exact[::100] = 1
    k_res = kupiec_pof_test(v_exact, alpha=0.01)
    assert k_res.lr_pof < 1e-12
    assert k_res.p_value == pytest.approx(1.0, abs=1e-9)

    # 2. Clustered breaches => Christoffersen rejects independence strongly
    v_clust = np.zeros(1000, dtype=int)
    v_clust[100:110] = 1
    c_res = christoffersen_cc_test(v_clust, alpha=0.01)
    assert c_res.p_value_ind < 1e-6

    # 3. Newey-West HAC parity against statsmodels
    rng = np.random.default_rng(11)
    e = rng.normal(0.0, 0.02, size=120)
    ar1 = np.zeros(120)
    for i in range(1, 120):
        ar1[i] = 0.4 * ar1[i - 1] + e[i] + 0.005

    mu, se_hac, t_stat, p_val = newey_west_tstat(ar1, lags=4)
    sm_res = sm.OLS(ar1, np.ones((len(ar1), 1))).fit().get_robustcov_results(
        cov_type="HAC", maxlags=4, use_correction=False
    )
    assert se_hac == pytest.approx(float(sm_res.bse[0]), rel=1e-10)
    assert t_stat == pytest.approx(float(sm_res.tvalues[0]), rel=1e-10)

    # Multi-factor NW check
    dates = pd.date_range("2015-01-31", periods=120, freq="ME")
    f1 = rng.normal(0.005, 0.04, size=120)
    y_ser = pd.Series(0.003 + 1.1 * f1 + e, index=dates)
    f_df = pd.DataFrame({"MKT": f1}, index=dates)
    attr = factor_attribution_nw(y_ser, f_df, lags=3)
    sm_ols = sm.OLS(y_ser.to_numpy(), sm.add_constant(f_df.to_numpy())).fit().get_robustcov_results(
        cov_type="HAC", maxlags=3, use_correction=False
    )
    assert attr.alpha_tstat_nw == pytest.approx(float(sm_ols.tvalues[0]), rel=1e-10)
    assert attr.beta_tstats_nw["MKT"] == pytest.approx(float(sm_ols.tvalues[1]), rel=1e-10)

    # 4. Deflated Sharpe Ratio decreases strictly as multiple testing K grows
    dsr_1 = deflated_sharpe_ratio(ar1, n_trials=1)
    dsr_10 = deflated_sharpe_ratio(ar1, n_trials=10)
    dsr_100 = deflated_sharpe_ratio(ar1, n_trials=100)
    assert dsr_1 > dsr_10 > dsr_100

    # 5. Quick smoke check of OOS RMT calibration backtest improvements
    n_a, n_t = 40, 260
    fac = rng.standard_normal((n_t, 2))
    load = rng.normal(0.0, 0.5, size=(n_a, 2))
    rets = pd.DataFrame((fac @ load.T + rng.standard_normal((n_t, n_a)) * 0.7) * 0.02)
    bt = run_rmt_var_calibration_backtest(rets, est_window=60, alpha=0.01)
    assert bt.rmt.mean_condition_number < bt.raw.mean_condition_number
