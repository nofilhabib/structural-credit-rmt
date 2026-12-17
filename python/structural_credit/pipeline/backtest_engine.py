from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, t as student_t

import structural_credit as sc


@dataclass
class KupiecResult:
    n_obs: int
    n_violations: int
    violation_rate: float
    expected_rate: float
    lr_pof: float
    p_value: float


@dataclass
class ChristoffersenResult:
    n00: int
    n01: int
    n10: int
    n11: int
    lr_pof: float
    lr_ind: float
    lr_cc: float
    p_value_ind: float
    p_value_cc: float


@dataclass
class RmtVarCalibrationMetrics:
    label: str
    kupiec: KupiecResult
    christoffersen: ChristoffersenResult
    acerbi_z2: float
    mean_condition_number: float
    mean_var_forecast: float
    mean_es_forecast: float
    realized_portfolio_vol_ann: float


@dataclass
class RmtVarBacktestResult:
    n_assets: int
    est_window: int
    q_ratio: float
    n_oos_periods: int
    alpha: float
    raw: RmtVarCalibrationMetrics
    rmt: RmtVarCalibrationMetrics
    mean_signal_modes: float


@dataclass
class FactorAttributionResult:
    alpha_periodic: float
    alpha_annualized: float
    alpha_tstat_nw: float
    alpha_pvalue_nw: float
    betas: dict[str, float]
    beta_tstats_nw: dict[str, float]
    r_squared: float
    n_obs: int
    nw_lags: int


@dataclass
class BacktestResult:
    n_periods: int
    periods_per_year: int
    annualized_return: float
    annualized_vol: float
    sharpe_ratio: float
    deflated_sharpe_ratio: float
    max_drawdown: float
    mean_monthly_turnover: float
    newey_west_tstat: float
    newey_west_pvalue: float
    returns: pd.Series
    cumulative_returns: pd.Series
    survivorship_caveat: str


def kupiec_pof_test(violations: np.ndarray | pd.Series | list[bool | int], alpha: float = 0.01) -> KupiecResult:
    """
    Kupiec (1995) Proportion of Failures (POF) unconditional coverage likelihood-ratio test.
    Under H0: E[I_t] = alpha, LR_POF ~ chi2(1).
    """
    v = np.asarray(violations, dtype=np.int64).ravel()
    t = int(v.size)
    if t == 0:
        raise ValueError("violations array must be non-empty")
    x = int(np.sum(v != 0))
    p_hat = x / float(t)

    def _safe_term(count: int, p_val: float) -> float:
        return 0.0 if count == 0 else float(count) * math.log(max(p_val, 1e-300))

    ll_null = _safe_term(t - x, 1.0 - alpha) + _safe_term(x, alpha)
    ll_alt = _safe_term(t - x, 1.0 - p_hat) + _safe_term(x, p_hat)
    lr = max(0.0, -2.0 * (ll_null - ll_alt))
    p_val = float(chi2.sf(lr, df=1))
    return KupiecResult(
        n_obs=t,
        n_violations=x,
        violation_rate=p_hat,
        expected_rate=float(alpha),
        lr_pof=lr,
        p_value=p_val,
    )


def christoffersen_cc_test(
    violations: np.ndarray | pd.Series | list[bool | int], alpha: float = 0.01
) -> ChristoffersenResult:
    """
    Christoffersen (1998) Markov independence and conditional coverage likelihood-ratio test.
    LR_CC = LR_POF + LR_IND ~ chi2(2).
    """
    v = (np.asarray(violations, dtype=np.int64).ravel() != 0).astype(np.int64)
    if v.size < 2:
        raise ValueError("Need at least 2 observations for Christoffersen transition matrix")

    kup = kupiec_pof_test(v, alpha=alpha)
    prev = v[:-1]
    curr = v[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))

    def _safe_term(count: int, p_val: float) -> float:
        return 0.0 if count == 0 else float(count) * math.log(max(p_val, 1e-300))

    n0 = n00 + n01
    n1 = n10 + n11
    pi0 = (n01 / float(n0)) if n0 > 0 else 0.0
    pi1 = (n11 / float(n1)) if n1 > 0 else 0.0
    pi = (n01 + n11) / float(max(1, n0 + n1))

    ll_ind_null = _safe_term(n00 + n10, 1.0 - pi) + _safe_term(n01 + n11, pi)
    ll_ind_alt = (
        _safe_term(n00, 1.0 - pi0)
        + _safe_term(n01, pi0)
        + _safe_term(n10, 1.0 - pi1)
        + _safe_term(n11, pi1)
    )
    lr_ind = max(0.0, -2.0 * (ll_ind_null - ll_ind_alt))
    lr_cc = kup.lr_pof + lr_ind
    return ChristoffersenResult(
        n00=n00,
        n01=n01,
        n10=n10,
        n11=n11,
        lr_pof=kup.lr_pof,
        lr_ind=lr_ind,
        lr_cc=lr_cc,
        p_value_ind=float(chi2.sf(lr_ind, df=1)),
        p_value_cc=float(chi2.sf(lr_cc, df=2)),
    )


def acerbi_szekely_z2(
    returns: np.ndarray | pd.Series,
    var_series: np.ndarray | pd.Series,
    es_series: np.ndarray | pd.Series,
    alpha: float = 0.01,
) -> float:
    """
    Acerbi & Szekely (2014) Z2 Expected Shortfall calibration diagnostic.
    Loss L_t = -returns_t, positive VaR/ES loss forecasts:
      Z2 = (1 / T) * sum_t [(L_t * 1{L_t > VaR_t}) / (alpha * ES_t)] - 1
    Exact calibration => E[Z2] = 0.0; Z2 > 0 indicates tail-risk underestimation.
    """
    r = np.asarray(returns, dtype=np.float64)
    v = np.asarray(var_series, dtype=np.float64)
    es = np.asarray(es_series, dtype=np.float64)
    losses = -r
    breach = losses > v
    denom = np.maximum(es, 1e-12) * float(alpha)
    ratio = np.where(breach, losses / denom, 0.0)
    return float(np.mean(ratio) - 1.0)


def _solve_min_variance_weights(cov: np.ndarray, long_only: bool = False) -> np.ndarray:
    """Solve min w^T cov w s.t. sum(w) = 1 (analytical unconstrained or projected long-only)."""
    n = cov.shape[0]
    ones = np.ones(n, dtype=np.float64)
    inv_cov_ones = np.linalg.solve(cov + 1e-8 * np.eye(n), ones)
    denom = float(ones @ inv_cov_ones)
    if not math.isfinite(denom) or abs(denom) < 1e-12:
        return ones / float(n)
    w = inv_cov_ones / denom
    if long_only:
        w = np.maximum(w, 0.0)
        s = float(np.sum(w))
        return (w / s) if s > 0.0 else (ones / float(n))
    return w


def run_rmt_var_calibration_backtest(
    mtm_returns_df: pd.DataFrame,
    est_window: int = 156,
    alpha: float = 0.01,
    t_df: float = 4.5,
    portfolio_mode: str = "min_variance",
) -> RmtVarBacktestResult:
    """
    Walk-forward out-of-sample Mark-to-Market credit return VaR calibration comparing
    Raw Sample Correlation vs. RMT Marchenko-Pastur Denoised Correlation.

    Because finite-sample Wishart noise (q = N / T_est) systematically depresses the
    smallest eigenvalues of Sigma_hat, raw correlation matrices severely under-predict
    out-of-sample variance and tail VaR for hedged/minimum-variance credit books,
    failing Kupiec-POF and Christoffersen tests.
    """
    mat = mtm_returns_df.to_numpy(dtype=np.float64)
    t_total, n_assets = mat.shape
    if t_total <= est_window + 10:
        raise ValueError(f"Need > {est_window + 10} rows for OOS backtest, got {t_total}")

    q_scale = float(student_t.ppf(1.0 - alpha, df=t_df)) * math.sqrt((t_df - 2.0) / t_df)
    # Analytical Expected Shortfall multiplier for standardized Student-t(df) (unit variance)
    t_raw_q = float(student_t.ppf(1.0 - alpha, df=t_df))
    pdf_q = float(student_t.pdf(t_raw_q, df=t_df))
    es_mult_unit = (
        ((t_df + t_raw_q * t_raw_q) / ((t_df - 1.0) * alpha)) * pdf_q * math.sqrt((t_df - 2.0) / t_df)
    )

    ret_raw, var_raw, es_raw, cond_raw = [], [], [], []
    ret_rmt, var_rmt, es_rmt, cond_rmt = [], [], [], []
    sig_modes = []

    for t in range(est_window, t_total):
        hist = mat[t - est_window : t]
        nxt = mat[t]

        sds = np.std(hist, axis=0, ddof=1)
        sds = np.maximum(sds, 1e-8)
        corr_raw = np.corrcoef(hist, rowvar=False)
        corr_raw = 0.5 * (corr_raw + corr_raw.T)
        np.fill_diagonal(corr_raw, 1.0)

        rmt_res = sc.denoise_correlation_rmt(np.ascontiguousarray(corr_raw), est_window)
        corr_rmt = rmt_res.denoised_corr

        sig_modes.append(rmt_res.num_signal_modes)
        cond_raw.append(rmt_res.condition_number_raw)
        cond_rmt.append(rmt_res.condition_number_denoised)

        # Ensure raw correlation is minimally regularized for inversion if nearly singular
        vals_r = np.linalg.eigvalsh(corr_raw)
        if np.min(vals_r) < 1e-6:
            vecs_r = np.linalg.eigh(corr_raw)[1]
            corr_raw_psd = (vecs_r * np.maximum(vals_r, 1e-6)) @ vecs_r.T
            d_r = np.sqrt(np.diag(corr_raw_psd))
            corr_raw_psd = corr_raw_psd / np.outer(d_r, d_r)
        else:
            corr_raw_psd = corr_raw

        cov_raw = np.outer(sds, sds) * corr_raw_psd
        cov_rmt = np.outer(sds, sds) * corr_rmt

        if portfolio_mode == "equal_weight":
            w_raw = np.full(n_assets, 1.0 / n_assets)
            w_rmt = w_raw
        else:
            w_raw = _solve_min_variance_weights(cov_raw, long_only=False)
            w_rmt = _solve_min_variance_weights(cov_rmt, long_only=False)

        sig_p_raw = math.sqrt(max(1e-16, float(w_raw @ cov_raw @ w_raw)))
        sig_p_rmt = math.sqrt(max(1e-16, float(w_rmt @ cov_rmt @ w_rmt)))

        ret_raw.append(float(w_raw @ nxt))
        var_raw.append(sig_p_raw * q_scale)
        es_raw.append(sig_p_raw * es_mult_unit)

        ret_rmt.append(float(w_rmt @ nxt))
        var_rmt.append(sig_p_rmt * q_scale)
        es_rmt.append(sig_p_rmt * es_mult_unit)

    def _summarize(label: str, rets: list[float], vs: list[float], ess: list[float], conds: list[float]):
        r_arr = np.asarray(rets, dtype=np.float64)
        v_arr = np.asarray(vs, dtype=np.float64)
        e_arr = np.asarray(ess, dtype=np.float64)
        viol = (-r_arr) > v_arr
        return RmtVarCalibrationMetrics(
            label=label,
            kupiec=kupiec_pof_test(viol, alpha=alpha),
            christoffersen=christoffersen_cc_test(viol, alpha=alpha),
            acerbi_z2=acerbi_szekely_z2(r_arr, v_arr, e_arr, alpha=alpha),
            mean_condition_number=float(np.mean(conds)),
            mean_var_forecast=float(np.mean(v_arr)),
            mean_es_forecast=float(np.mean(e_arr)),
            realized_portfolio_vol_ann=float(np.std(r_arr, ddof=1) * math.sqrt(52.0)),
        )

    return RmtVarBacktestResult(
        n_assets=n_assets,
        est_window=est_window,
        q_ratio=float(n_assets) / float(est_window),
        n_oos_periods=len(ret_raw),
        alpha=float(alpha),
        raw=_summarize("Raw Sample Correlation", ret_raw, var_raw, es_raw, cond_raw),
        rmt=_summarize("RMT Marchenko-Pastur Denoised", ret_rmt, var_rmt, es_rmt, cond_rmt),
        mean_signal_modes=float(np.mean(sig_modes)),
    )


def newey_west_tstat(
    returns: np.ndarray | pd.Series, lags: Optional[int] = None
) -> tuple[float, float, float, float]:
    """
    Compute sample mean, Newey-West HAC standard error (Bartlett kernel), t-stat, and 2-sided p-value.
    Matches statsmodels OLS(..., np.ones).fit().get_robustcov_results(cov_type="HAC", use_correction=False).
    """
    y = np.asarray(returns, dtype=np.float64).ravel()
    y = y[np.isfinite(y)]
    t = int(y.size)
    if t < 2:
        return (0.0, 0.0, 0.0, 1.0)
    mu = float(np.mean(y))
    u = y - mu
    max_lags = int(math.floor(4.0 * ((t / 100.0) ** (2.0 / 9.0)))) if lags is None else max(0, int(lags))
    max_lags = min(max_lags, t - 1)

    gamma0 = float(np.dot(u, u) / float(t))
    omega = gamma0
    for ell in range(1, max_lags + 1):
        w = 1.0 - ell / float(max_lags + 1)
        cov_ell = float(np.dot(u[ell:], u[:-ell]) / float(t))
        omega += 2.0 * w * cov_ell

    se_hac = math.sqrt(max(1e-24, omega / float(t)))
    t_stat = mu / se_hac
    p_val = float(2.0 * norm.sf(abs(t_stat)))
    return (mu, se_hac, t_stat, p_val)


def factor_attribution_nw(
    strategy_returns: pd.Series,
    factors_df: pd.DataFrame,
    lags: Optional[int] = None,
    periods_per_year: int = 12,
) -> FactorAttributionResult:
    """
    OLS multi-factor regression with Newey-West (Bartlett kernel) HAC standard errors.
    """
    joined = pd.concat([strategy_returns.rename("__y__"), factors_df], axis=1).dropna()
    n = len(joined)
    factor_cols = list(factors_df.columns)
    k = 1 + len(factor_cols)
    if n <= k + 2:
        raise ValueError("Insufficient observations for factor attribution")

    y = joined["__y__"].to_numpy(dtype=np.float64)
    x = np.column_stack([np.ones(n, dtype=np.float64), joined[factor_cols].to_numpy(dtype=np.float64)])

    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ (x.T @ y)
    resid = y - x @ beta

    ss_res = float(np.dot(resid, resid))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(1e-24, ss_tot)

    max_lags = int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))) if lags is None else max(0, int(lags))
    max_lags = min(max_lags, n - 1)

    xu = x * resid[:, None]
    s_hat = xu.T @ xu
    for ell in range(1, max_lags + 1):
        w = 1.0 - ell / float(max_lags + 1)
        gamma_ell = xu[ell:].T @ xu[:-ell]
        s_hat += w * (gamma_ell + gamma_ell.T)

    cov_nw = xtx_inv @ s_hat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov_nw), 1e-24))
    t_stats = beta / se

    alpha_p = float(beta[0])
    alpha_t = float(t_stats[0])
    alpha_pval = float(2.0 * norm.sf(abs(alpha_t)))
    return FactorAttributionResult(
        alpha_periodic=alpha_p,
        alpha_annualized=alpha_p * float(periods_per_year),
        alpha_tstat_nw=alpha_t,
        alpha_pvalue_nw=alpha_pval,
        betas={col: float(beta[idx + 1]) for idx, col in enumerate(factor_cols)},
        beta_tstats_nw={col: float(t_stats[idx + 1]) for idx, col in enumerate(factor_cols)},
        r_squared=r2,
        n_obs=n,
        nw_lags=max_lags,
    )


def deflated_sharpe_ratio(
    returns: np.ndarray | pd.Series,
    n_trials: int = 1,
    periods_per_year: int = 12,
    trial_sr_std: Optional[float] = None,
) -> float:
    """
    Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR):
    Probabilistic Sharpe Ratio adjusted for non-normality (skewness & kurtosis),
    sample length T, and selection bias across K = n_trials tested strategies.
    """
    r = np.asarray(returns, dtype=np.float64).ravel()
    r = r[np.isfinite(r)]
    t = int(r.size)
    if t < 4:
        return 0.5

    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-16:
        return 0.5

    sr_per = mu / sd
    z = (r - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt_raw = float(np.mean(z ** 4))

    # Threshold Sharpe SR* from extreme-value maximum of K independent trials
    if n_trials <= 1:
        sr0 = 0.0
    else:
        gamma_em = 0.5772156649015329
        sr_sd = (1.0 / math.sqrt(float(t - 1))) if trial_sr_std is None else float(trial_sr_std)
        z1 = float(norm.ppf(1.0 - 1.0 / float(n_trials)))
        z2 = float(norm.ppf(1.0 - 1.0 / (float(n_trials) * math.e)))
        sr0 = sr_sd * ((1.0 - gamma_em) * z1 + gamma_em * z2)

    denom_var = max(1e-12, 1.0 - skew * sr_per + ((kurt_raw - 1.0) / 4.0) * (sr_per ** 2))
    z_stat = (sr_per - sr0) * math.sqrt(float(t - 1)) / math.sqrt(denom_var)
    _ = periods_per_year
    return float(norm.cdf(z_stat))


def run_cross_sectional_backtest(
    panel_df: pd.DataFrame,
    signal_col: str = "dd_momentum_12m",
    return_col: str = "fwd_ret_1m",
    date_col: str = "date",
    ticker_col: str = "ticker",
    n_quantiles: int = 5,
    half_spread_bps: float = 12.5,
    borrow_fee_bps_ann: float = 50.0,
    n_trials: int = 1,
    periods_per_year: int = 12,
    long_high_signal: bool = True,
) -> BacktestResult:
    """
    Monthly rebalanced cross-sectional quintile long-short walk-forward backtest
    with explicit half-spread trading costs, short borrow fee, Newey-West t-stats,
    and Deflated Sharpe Ratio.
    """
    df = panel_df[[date_col, ticker_col, signal_col, return_col]].dropna().copy()
    dates = sorted(df[date_col].unique())
    if len(dates) < 3:
        raise ValueError("Need at least 3 rebalancing dates")

    cost_rate = half_spread_bps / 10000.0
    borrow_per_period = (borrow_fee_bps_ann / 10000.0) / float(periods_per_year)

    prev_long: dict[str, float] = {}
    prev_short: dict[str, float] = {}
    period_rets: list[float] = []
    period_dates = []
    turnovers: list[float] = []

    for dt in dates:
        cs = df[df[date_col] == dt].copy()
        if len(cs) < n_quantiles * 2:
            continue
        cs = cs.sort_values(signal_col, ascending=True)
        q_size = len(cs) // n_quantiles
        bottom = cs.iloc[:q_size]
        top = cs.iloc[-q_size:]
        long_leg = top if long_high_signal else bottom
        short_leg = bottom if long_high_signal else top

        w_l = {str(tk): 1.0 / len(long_leg) for tk in long_leg[ticker_col]}
        w_s = {str(tk): 1.0 / len(short_leg) for tk in short_leg[ticker_col]}

        all_l = set(prev_long) | set(w_l)
        all_s = set(prev_short) | set(w_s)
        to_l = 0.5 * sum(abs(w_l.get(k, 0.0) - prev_long.get(k, 0.0)) for k in all_l)
        to_s = 0.5 * sum(abs(w_s.get(k, 0.0) - prev_short.get(k, 0.0)) for k in all_s)
        turnover = to_l + to_s  # one-way per leg summed across long + short
        turnovers.append(turnover)

        gross_l = float(long_leg[return_col].mean())
        gross_s = float(short_leg[return_col].mean())
        # Two trades per unit of turnover (exit old + enter new = 2 * one-way turnover per leg)
        tc = 2.0 * turnover * cost_rate + borrow_per_period
        net_ret = (gross_l - gross_s) - tc

        period_rets.append(net_ret)
        period_dates.append(dt)
        prev_long = w_l
        prev_short = w_s

    ret_series = pd.Series(period_rets, index=pd.DatetimeIndex(period_dates), name="ls_net_return")
    cum_series = (1.0 + ret_series).cumprod()
    running_peak = cum_series.cummax()
    mdd = float(((cum_series / running_peak) - 1.0).min())

    arr = ret_series.to_numpy(dtype=np.float64)
    ann_ret = float(np.mean(arr) * periods_per_year)
    ann_vol = float(np.std(arr, ddof=1) * math.sqrt(periods_per_year))
    sharpe = (ann_ret / ann_vol) if ann_vol > 1e-12 else 0.0
    _, _, nw_t, nw_p = newey_west_tstat(arr)
    dsr = deflated_sharpe_ratio(arr, n_trials=n_trials, periods_per_year=periods_per_year)

    caveat = (
        "Survivorship-Bias Disclosure: Universe and default realizations must use "
        "point-in-time index membership and delisting returns (e.g., CRSP/Compustat/EDGAR) "
        "before claiming live cross-sectional credit alpha; free retail equity feeds omit delisted defaults."
    )

    return BacktestResult(
        n_periods=len(arr),
        periods_per_year=periods_per_year,
        annualized_return=ann_ret,
        annualized_vol=ann_vol,
        sharpe_ratio=sharpe,
        deflated_sharpe_ratio=dsr,
        max_drawdown=mdd,
        mean_monthly_turnover=float(np.mean(turnovers)) if turnovers else 0.0,
        newey_west_tstat=nw_t,
        newey_west_pvalue=nw_p,
        returns=ret_series,
        cumulative_returns=cum_series,
        survivorship_caveat=caveat,
    )
