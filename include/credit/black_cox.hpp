#pragma once

#include <limits>

namespace credit {

struct BlackCoxResult {
  double barrier_k0{0.0};
  double barrier_growth_rate{0.0};
  double recovery_rate{0.40};
  double pd_fp_rn{0.0};
  double pd_fp_physical{0.0};
  double dd_equivalent_rn{50.0};
  double implied_debt_value{0.0};
  double implied_spread_decimal{0.0};
  double implied_spread_bps{0.0};
  double pd_uplift_ratio{1.0};
  bool already_breached{false};
};

/// Compute closed-form Black-Cox (1976) first-passage PD over [0, T] for exponential
/// safety covenant K(t) = D * exp(-gamma * (T - t)), K0 = D * exp(-gamma * T).
double first_passage_pd(double v0,
                        double k0,
                        double sigma_v,
                        double nu,
                        double horizon_years) noexcept;

/// Compute full Black-Cox (1976) first-passage metrics and implied spread given
/// calibrated structural parameters (v0, sigma_v).
/// Pass barrier_growth_rate = NaN to default gamma = risk_free_rate.
BlackCoxResult compute_black_cox(
    double v0,
    double sigma_v,
    double default_point,
    double risk_free_rate,
    double asset_drift,
    double horizon_years = 1.0,
    double barrier_growth_rate = std::numeric_limits<double>::quiet_NaN(),
    double recovery_rate = 0.40,
    double merton_pd_rn = std::numeric_limits<double>::quiet_NaN()) noexcept;

}  // namespace credit
