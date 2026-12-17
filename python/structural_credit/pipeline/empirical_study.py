from __future__ import annotations

import numpy as np
import pandas as pd

import structural_credit as sc
from .backtest_engine import run_cross_sectional_backtest, run_rmt_var_calibration_backtest
from .pit_aligner import align_point_in_time_panel, assert_no_lookahead


def simulate_structural_panel_and_mtm_returns(
    n_firms: int = 100,
    n_weeks: int = 410,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate a reproducible 3-factor structural credit economy (100 issuers x 410 weeks ~ 8y):
    returns (pit_daily_panel_sample, mtm_weekly_bond_returns, factor_returns).
    """
    rng = np.random.default_rng(seed)

    # 3 systematic credit factors (market + 2 sector clusters) + idiosyncratic noise
    n_factors = 3
    loadings = np.zeros((n_firms, n_factors), dtype=np.float64)
    for i in range(n_firms):
        primary = i % n_factors
        loadings[i, primary] = 0.48
        loadings[i, (primary + 1) % n_factors] = 0.12
    # Idiosyncratic weekly vol scaled for realistic annual asset vols ~ 20% - 35%
    sigma_v_ann = rng.uniform(0.18, 0.36, size=n_firms)
    sigma_w = sigma_v_ann / np.sqrt(52.0)

    true_corr = loadings @ loadings.T
    idio_var = np.maximum(0.05, 1.0 - np.diag(true_corr))
    idio_sd = np.sqrt(idio_var)

    # Student-t(df=4.5) fat-tailed macro shocks + Gaussian idiosyncratic residuals
    df = 4.5
    chi2_draws = rng.chisquare(df=df, size=(n_weeks, 1))
    macro_scale = np.sqrt((df - 2.0) / df) / np.sqrt(chi2_draws / df)
    factors = rng.standard_normal((n_weeks, n_factors)) * macro_scale
    idio = rng.standard_normal((n_weeks, n_firms)) * idio_sd[None, :]
    std_shocks = factors @ loadings.T + idio
    asset_log_ret = std_shocks * sigma_w[None, :]

    # Map weekly asset shocks into Mark-to-Market risky debt returns (Delta_B * V/B elasticity)
    # and simulate deteriorating vs improving leverage paths
    dates = pd.date_range("2018-01-05", periods=n_weeks, freq="W-FRI")
    debt_delta_proxy = rng.uniform(0.04, 0.28, size=n_firms)  # higher for riskier issuers
    mtm_debt_ret = asset_log_ret * debt_delta_proxy[None, :]

    mtm_df = pd.DataFrame(mtm_debt_ret, index=dates, columns=[f"ISS_{i:03d}" for i in range(n_firms)])
    factor_df = pd.DataFrame(
        factors * (0.15 / np.sqrt(52.0)), index=dates, columns=["MKT", "SEC_A", "SEC_B"]
    )

    # Also build a compact daily-step PIT equity/balance-sheet panel (60 firms x 760 business days)
    b_dates = pd.bdate_range("2022-01-03", periods=760)
    n_eq = 60
    price_rows = []
    bs_rows = []
    q_dates = pd.date_range("2021-09-30", end="2024-12-31", freq="QE")
    for i in range(n_eq):
        tk = f"EQ_{i:03d}"
        s0 = float(rng.uniform(25.0, 220.0))
        shares = float(rng.uniform(1e8, 8e8))
        vol_i = float(rng.uniform(0.20, 0.55))
        daily_r = rng.normal(0.08 / 252.0, vol_i / np.sqrt(252.0), size=len(b_dates))
        prices = s0 * np.exp(np.cumsum(daily_r))
        for d_idx, dt in enumerate(b_dates):
            price_rows.append(
                {
                    "ticker": tk,
                    "date": dt,
                    "price": float(prices[d_idx]),
                    "market_cap": float(prices[d_idx] * shares),
                }
            )
        base_st = float(s0 * shares * rng.uniform(0.05, 0.25))
        base_lt = float(s0 * shares * rng.uniform(0.15, 0.90))
        for q_idx, qd in enumerate(q_dates):
            bs_rows.append(
                {
                    "ticker": tk,
                    "period_end": qd,
                    "short_term_debt": base_st * (1.0 + 0.01 * q_idx),
                    "long_term_debt": base_lt * (1.0 + 0.015 * q_idx),
                }
            )
    rates_df = pd.DataFrame({"date": b_dates, "risk_free_rate": 0.0425})
    pit_panel = align_point_in_time_panel(
        pd.DataFrame(price_rows), pd.DataFrame(bs_rows), rates_df, filing_lag_days=45
    )
    assert_no_lookahead(pit_panel, filing_lag_days=45)
    return pit_panel, mtm_df, factor_df


def run_empirical_study() -> dict[str, object]:
    pit_panel, mtm_df, _ = simulate_structural_panel_and_mtm_returns()

    # 1. RMT vs Raw Sample VaR Calibration Backtest (N=100, T_est=156 => q=0.641)
    rmt_bt = run_rmt_var_calibration_backtest(
        mtm_df, est_window=156, alpha=0.01, t_df=4.5, portfolio_mode="min_variance"
    )

    # 2. Student-t Copula Importance Sampling vs Antithetic PRNG Variance Reduction (M=50, N=20,000)
    m = 50
    notionals = np.full(m, 10.0e6, dtype=np.float64)
    recoveries = np.full(m, 0.40, dtype=np.float64)
    pds = np.linspace(0.004, 0.020, m, dtype=np.float64)
    corr = np.full((m, m), 0.35, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)

    es_prng, es_sobol, es_is = [], [], []
    for seed in range(100, 120):
        es_prng.append(
            sc.simulate_copula_var(
                notionals, recoveries, pds, corr, copula="student_t", sampling="prng", num_trials=10000, t_df=4.0, seed=seed
            ).es_99
        )
        es_sobol.append(
            sc.simulate_copula_var(
                notionals, recoveries, pds, corr, copula="student_t", sampling="sobol", num_trials=10000, t_df=4.0, seed=seed
            ).es_99
        )
        es_is.append(
            sc.simulate_copula_var(
                notionals, recoveries, pds, corr, copula="student_t", sampling="importance_sampling", num_trials=10000, t_df=4.0, seed=seed
            ).es_99
        )

    # 3. Point-in-Time monthly DD-momentum cross-sectional walk-forward study
    pit_panel["month"] = pit_panel["date"].dt.to_period("M")
    monthly = (
        pit_panel.sort_values(["ticker", "date"])
        .groupby(["ticker", "month"], as_index=False)
        .last()
    )
    monthly["dd_momentum_3m"] = monthly.groupby("ticker")["dd_risk_neutral"].diff(3)
    monthly["fwd_ret_1m"] = monthly.groupby("ticker")["price"].pct_change().shift(-1)
    cs_bt = run_cross_sectional_backtest(
        monthly.dropna(subset=["dd_momentum_3m", "fwd_ret_1m"]),
        signal_col="dd_momentum_3m",
        return_col="fwd_ret_1m",
        half_spread_bps=12.5,
        borrow_fee_bps_ann=50.0,
        n_trials=5,
    )

    prng_std = float(np.std(es_prng, ddof=1))
    sobol_std = float(np.std(es_sobol, ddof=1))
    is_std = float(np.std(es_is, ddof=1))

    summary = {
        "pit_rows": len(pit_panel),
        "rmt_backtest": rmt_bt,
        "copula_vr": {
            "prng_mean_es99": float(np.mean(es_prng)),
            "prng_std_es99": prng_std,
            "sobol_mean_es99": float(np.mean(es_sobol)),
            "sobol_std_es99": sobol_std,
            "is_mean_es99": float(np.mean(es_is)),
            "is_std_es99": is_std,
            "is_variance_reduction": (prng_std / is_std) ** 2 if is_std > 0 else 0.0,
        },
        "cs_backtest": cs_bt,
    }
    return summary


if __name__ == "__main__":
    res = run_empirical_study()
    bt = res["rmt_backtest"]
    cvr = res["copula_vr"]
    cs = res["cs_backtest"]
    print(f"=== PIT Panel Solved Rows (45d SEC lag verified): {res['pit_rows']} ===")
    print(f"=== RMT Out-of-Sample VaR Backtest (N={bt.n_assets}, T_est={bt.est_window}, q={bt.q_ratio:.3f}, OOS={bt.n_oos_periods}w) ===")
    for m in (bt.raw, bt.rmt):
        print(
            f"  {m.label:32s} | breaches={m.kupiec.n_violations}/{m.kupiec.n_obs} "
            f"({m.kupiec.violation_rate*100:.2f}% vs 1.00%) | Kupiec p={m.kupiec.p_value:.4f} | "
            f"Christoffersen CC p={m.christoffersen.p_value_cc:.4f} | Z2={m.acerbi_z2:+.3f} | "
            f"mean cond={m.mean_condition_number:.1f}"
        )
    print("=== Student-t(df=4) Copula 99% ES Variance Reduction (20 seeds, M=50, N=10k) ===")
    print(
        f"  PRNG+Antithetic : ES99=${cvr['prng_mean_es99']/1e6:.2f}M (std=${cvr['prng_std_es99']/1e6:.3f}M)\n"
        f"  Sobol QMC       : ES99=${cvr['sobol_mean_es99']/1e6:.2f}M (std=${cvr['sobol_std_es99']/1e6:.3f}M)\n"
        f"  Importance Samp : ES99=${cvr['is_mean_es99']/1e6:.2f}M (std=${cvr['is_std_es99']/1e6:.3f}M, "
        f"var_ratio={cvr['is_variance_reduction']:.1f}x)"
    )
    print(
        f"=== Cross-Sectional Walk-Forward Study ({cs.n_periods}m, 5 trials DSR) ===\n"
        f"  AnnRet={cs.annualized_return*100:.2f}%, Sharpe={cs.sharpe_ratio:.2f}, "
        f"NW-t={cs.newey_west_tstat:.2f}, DSR={cs.deflated_sharpe_ratio:.3f}, "
        f"Turnover={cs.mean_monthly_turnover*100:.1f}%"
    )
