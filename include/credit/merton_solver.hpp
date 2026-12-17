#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "credit/black_cox.hpp"

namespace credit {

struct MertonInput {
  double equity_value{0.0};
  double equity_vol{0.0};
  double default_point{0.0};
  double risk_free_rate{0.04};
  double horizon_years{1.0};
  double equity_risk_premium{0.05};
  double asset_drift_override{std::numeric_limits<double>::quiet_NaN()};
  double barrier_growth_rate{std::numeric_limits<double>::quiet_NaN()};
  double recovery_rate{0.40};
};

struct MertonGreeks {
  double equity_delta{1.0};              // dE_0 / dV_0 = N(d1)
  double debt_delta{0.0};                // dB_0 / dV_0 = N(-d1)
  double spread_elasticity_asset_bps{0.0};  // ds_bps per +1% dV/V_0
  double spread_vega_bps_per_pct{0.0};      // ds_bps per +1 vol point (+0.01 sigma_V)
  double hedge_ratio_per_1m_debt{0.0};      // equity short ($) per $1M long debt
};

struct MertonResult {
  double v0{0.0};
  double sigma_v{0.0};
  double d1{50.0};
  double d2{50.0};
  double dd_risk_neutral{50.0};
  double dd_physical{50.0};
  double pd_risk_neutral{0.0};
  double pd_physical{0.0};
  double asset_drift{0.0};
  double implied_debt_value{0.0};
  double risk_free_debt_pv{0.0};
  double implied_spread_decimal{0.0};
  double implied_spread_bps{0.0};
  double leverage_ratio{0.0};
  double equity_to_asset_vol_ratio{1.0};
  double put_call_parity_error{0.0};
  bool solver_converged{false};
  int iterations{0};
  double residual_norm{0.0};
  MertonGreeks greeks{};
  BlackCoxResult black_cox{};
};

/// Non-owning Structure-of-Arrays view for zero-copy batch outputs.
/// Optional fields may be set to nullptr if not needed.
struct PanelBatchOutput {
  double* v0{nullptr};
  double* sigma_v{nullptr};
  double* d1{nullptr};
  double* d2{nullptr};
  double* dd_risk_neutral{nullptr};
  double* pd_risk_neutral{nullptr};
  double* implied_spread_bps{nullptr};
  double* black_cox_pd_rn{nullptr};
  double* black_cox_spread_bps{nullptr};
  double* equity_delta{nullptr};
  double* debt_delta{nullptr};
  double* residual_norm{nullptr};
  std::uint8_t* converged{nullptr};
};

/// Compute analytical capital-structure Greeks given solved Merton parameters.
MertonGreeks compute_merton_greeks(double v0,
                                   double sigma_v,
                                   double default_point,
                                   double horizon_years,
                                   double equity_value,
                                   double implied_debt_value,
                                   double d1) noexcept;

/// Solve the coupled Merton (1974) log-space system for a single firm observation.
/// Throws std::invalid_argument on invalid equity_value <= 0, equity_vol <= 0, or horizon_years <= 0.
MertonResult solve_merton(const MertonInput& input, bool compute_bc = true);

/// Fast OpenMP-parallel batch solver operating on contiguous Structure-of-Arrays buffers.
/// Zero heap allocation per element; safe for calling with Python GIL released.
void solve_panel_batch(const double* equity_value,
                       const double* equity_vol,
                       const double* default_point,
                       const double* risk_free_rate,
                       const double* horizon_years,
                       std::size_t n,
                       PanelBatchOutput out,
                       bool compute_bc = true,
                       double recovery_rate = 0.40,
                       int num_threads = 0);

/// Build diagnostics: true if compiled with OpenMP support.
bool has_openmp() noexcept;

/// Maximum OpenMP threads available (returns 1 when OpenMP is disabled).
int max_threads() noexcept;

}  // namespace credit
