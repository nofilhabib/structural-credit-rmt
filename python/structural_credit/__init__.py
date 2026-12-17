"""C++20 / Eigen3 / OpenMP structural credit risk & Random Matrix Theory engine."""

from __future__ import annotations

from ._credit_core import (
    BlackCoxResult,
    CopulaSimResult,
    MertonGreeks,
    MertonResult,
    RmtDenoiseResult,
    compute_black_cox,
    denoise_correlation_rmt,
    has_openmp,
    max_threads,
    simulate_copula_var,
    solve_merton,
    solve_panel_batch,
)

__all__ = [
    "BlackCoxResult",
    "CopulaSimResult",
    "MertonGreeks",
    "MertonResult",
    "RmtDenoiseResult",
    "compute_black_cox",
    "denoise_correlation_rmt",
    "has_openmp",
    "max_threads",
    "simulate_copula_var",
    "solve_merton",
    "solve_panel_batch",
]
