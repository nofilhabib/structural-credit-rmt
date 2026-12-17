"""Point-in-Time credit data alignment, RMT VaR backtesting, and cross-sectional evaluation."""

from .backtest_engine import (
    BacktestResult,
    ChristoffersenResult,
    FactorAttributionResult,
    KupiecResult,
    RmtVarBacktestResult,
    acerbi_szekely_z2,
    christoffersen_cc_test,
    deflated_sharpe_ratio,
    factor_attribution_nw,
    kupiec_pof_test,
    newey_west_tstat,
    run_cross_sectional_backtest,
    run_rmt_var_calibration_backtest,
)
from .pit_aligner import align_point_in_time_panel, assert_no_lookahead

__all__ = [
    "BacktestResult",
    "ChristoffersenResult",
    "FactorAttributionResult",
    "KupiecResult",
    "RmtVarBacktestResult",
    "acerbi_szekely_z2",
    "align_point_in_time_panel",
    "assert_no_lookahead",
    "christoffersen_cc_test",
    "deflated_sharpe_ratio",
    "factor_attribution_nw",
    "kupiec_pof_test",
    "newey_west_tstat",
    "run_cross_sectional_backtest",
    "run_rmt_var_calibration_backtest",
]
