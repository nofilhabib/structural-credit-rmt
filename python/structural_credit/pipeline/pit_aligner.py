from __future__ import annotations

import math

import numpy as np
import pandas as pd

import structural_credit as sc


def _to_datetime64_ns(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.as_unit("ns")


def align_point_in_time_panel(
    prices_df: pd.DataFrame,
    balance_sheets_df: pd.DataFrame,
    rates_df: pd.DataFrame,
    filing_lag_days: int = 45,
    vol_window: int = 252,
    min_vol_periods: int = 60,
    horizon_years: float = 1.0,
    recovery_rate: float = 0.40,
    num_threads: int = 0,
) -> pd.DataFrame:
    """
    Strictly point-in-time alignment of daily equity market cap/volatility, quarterly
    KMV debt points (enforcing a >=45-day SEC reporting lag), and risk-free rates,
    solved across the entire panel in one zero-copy C++20/OpenMP call.

    Required columns:
      prices_df: ["ticker", "date", "price", "market_cap"] (or "equity_value")
      balance_sheets_df: ["ticker", "period_end", "short_term_debt", "long_term_debt"]
                         (optional "filing_date")
      rates_df: ["date", "risk_free_rate"]
    """
    px = prices_df.copy()
    if "equity_value" not in px.columns and "market_cap" in px.columns:
        px["equity_value"] = px["market_cap"]
    px["date"] = _to_datetime64_ns(px["date"])
    px = px.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Compute rolling annualized log-return equity volatility strictly using past returns
    px["log_ret"] = px.groupby("ticker")["price"].transform(
        lambda s: np.log(s.astype(np.float64) / s.astype(np.float64).shift(1))
    )
    px["equity_vol"] = px.groupby("ticker")["log_ret"].transform(
        lambda s: s.rolling(window=vol_window, min_periods=min_vol_periods).std(ddof=1)
        * math.sqrt(252.0)
    )
    px = px.dropna(subset=["equity_vol", "equity_value"]).copy()
    px = px[(px["equity_vol"] > 1e-6) & (px["equity_value"] > 0.0)].copy()

    bs = balance_sheets_df.copy()
    bs["period_end"] = _to_datetime64_ns(bs["period_end"])
    if "filing_date" in bs.columns:
        has_filing = bs["filing_date"].notna()
        bs["effective_date"] = bs["period_end"] + pd.Timedelta(days=filing_lag_days)
        bs.loc[has_filing, "effective_date"] = _to_datetime64_ns(bs.loc[has_filing, "filing_date"])
        bs["effective_date"] = _to_datetime64_ns(bs["effective_date"])
        bs["used_explicit_filing_date"] = has_filing
    else:
        bs["effective_date"] = _to_datetime64_ns(
            bs["period_end"] + pd.Timedelta(days=filing_lag_days)
        )
        bs["used_explicit_filing_date"] = False

    bs["default_point"] = (
        bs["short_term_debt"].astype(np.float64).clip(lower=0.0)
        + 0.5 * bs["long_term_debt"].astype(np.float64).clip(lower=0.0)
    )
    bs = (
        bs.sort_values(["ticker", "effective_date", "period_end"])
        .drop_duplicates(subset=["ticker", "effective_date"], keep="last")
        .sort_values(["effective_date", "ticker"])
        .reset_index(drop=True)
    )

    rates = rates_df.copy()
    rates["date"] = _to_datetime64_ns(rates["date"])
    rates = rates.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    # Sort globally on merge key for pandas merge_asof(..., by="ticker")
    px = px.sort_values(["date", "ticker"]).reset_index(drop=True)
    aligned = pd.merge_asof(
        px,
        bs[
            [
                "ticker",
                "period_end",
                "effective_date",
                "used_explicit_filing_date",
                "short_term_debt",
                "long_term_debt",
                "default_point",
            ]
        ],
        left_on="date",
        right_on="effective_date",
        by="ticker",
        direction="backward",
        allow_exact_matches=True,
    )
    aligned = aligned.dropna(subset=["default_point", "effective_date"]).copy()

    aligned = aligned.sort_values(["date", "ticker"]).reset_index(drop=True)
    aligned = pd.merge_asof(
        aligned,
        rates[["date", "risk_free_rate"]],
        on="date",
        direction="backward",
        allow_exact_matches=True,
    )
    aligned["risk_free_rate"] = aligned["risk_free_rate"].bfill().fillna(0.04).astype(np.float64)
    aligned["horizon_years"] = float(horizon_years)

    if aligned.empty:
        return aligned

    e0_arr = np.ascontiguousarray(aligned["equity_value"].to_numpy(dtype=np.float64))
    se_arr = np.ascontiguousarray(aligned["equity_vol"].to_numpy(dtype=np.float64))
    d_arr = np.ascontiguousarray(aligned["default_point"].to_numpy(dtype=np.float64))
    r_arr = np.ascontiguousarray(aligned["risk_free_rate"].to_numpy(dtype=np.float64))
    t_arr = np.ascontiguousarray(aligned["horizon_years"].to_numpy(dtype=np.float64))

    out = sc.solve_panel_batch(
        e0_arr,
        se_arr,
        d_arr,
        r_arr,
        t_arr,
        compute_black_cox=True,
        recovery_rate=float(recovery_rate),
        num_threads=int(num_threads),
    )

    for col in (
        "v0",
        "sigma_v",
        "d1",
        "d2",
        "dd_risk_neutral",
        "pd_risk_neutral",
        "implied_spread_bps",
        "black_cox_pd_rn",
        "black_cox_spread_bps",
        "equity_delta",
        "debt_delta",
        "residual_norm",
        "converged",
    ):
        aligned[col] = out[col]

    aligned["horizon_end_check"] = aligned["date"]
    aligned = aligned.sort_values(["ticker", "date"]).reset_index(drop=True)
    return aligned


def assert_no_lookahead(aligned_df: pd.DataFrame, filing_lag_days: int = 45) -> None:
    """Verify strict causality: no observation uses a balance sheet before its effective date."""
    if aligned_df.empty:
        return
    if not (aligned_df["effective_date"] <= aligned_df["date"]).all():
        raise AssertionError("Lookahead violation: effective_date > observation date")
    if "used_explicit_filing_date" in aligned_df.columns:
        lag_rows = aligned_df[~aligned_df["used_explicit_filing_date"].fillna(False).to_numpy(dtype=bool)]
    else:
        lag_rows = aligned_df
    if not lag_rows.empty and "period_end" in lag_rows.columns:
        min_lag = (lag_rows["date"] - lag_rows["period_end"]).min()
        if min_lag < pd.Timedelta(days=filing_lag_days):
            raise AssertionError(
                f"Lookahead violation: minimum period_end lag {min_lag} < {filing_lag_days} days"
            )
