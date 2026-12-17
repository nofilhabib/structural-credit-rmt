#include "credit/black_cox.hpp"

#include <algorithm>
#include <cmath>

#include "credit/math_utils.hpp"

namespace credit {

double first_passage_pd(double v0,
                        double k0,
                        double sigma_v,
                        double nu,
                        double horizon_years) noexcept {
  if (k0 <= 0.0) {
    return 0.0;
  }
  if (v0 <= k0) {
    return 1.0;
  }
  const double vol_sqrt_t = sigma_v * std::sqrt(horizon_years);
  if (vol_sqrt_t <= 0.0) {
    return (v0 <= k0) ? 1.0 : 0.0;
  }

  const double log_ratio = std::log(v0 / k0);
  const double m = nu - 0.5 * sigma_v * sigma_v;
  const double z1 = (log_ratio + m * horizon_years) / vol_sqrt_t;
  const double z2 = (log_ratio - m * horizon_years) / vol_sqrt_t;

  const double t1 = math::norm_sf(z1);

  const double exponent = (2.0 * nu) / (sigma_v * sigma_v) - 1.0;
  const double log_t2 = exponent * std::log(k0 / v0) + math::log_norm_sf(z2);
  double t2 = 0.0;
  if (std::isfinite(log_t2) && log_t2 >= -745.0) {
    t2 = std::exp(std::min(0.0, log_t2));
  }

  const double pd_fp = t1 + t2;
  return std::min(1.0, std::max(t1, pd_fp));
}

BlackCoxResult compute_black_cox(double v0,
                                 double sigma_v,
                                 double default_point,
                                 double risk_free_rate,
                                 double asset_drift,
                                 double horizon_years,
                                 double barrier_growth_rate,
                                 double recovery_rate,
                                 double merton_pd_rn) noexcept {
  const double gamma =
      std::isnan(barrier_growth_rate) ? risk_free_rate : barrier_growth_rate;
  const double rec = std::clamp(recovery_rate, 0.0, 0.99);
  const double lgd = 1.0 - rec;

  if (default_point <= 0.0 || (default_point / std::max(v0, 1e-12)) < 1e-10) {
    BlackCoxResult out;
    out.barrier_growth_rate = gamma;
    out.recovery_rate = rec;
    return out;
  }

  const double k0 = default_point * std::exp(-gamma * horizon_years);
  const bool already_breached = (v0 <= k0);

  const double nu_rn = risk_free_rate - gamma;
  const double nu_phys = asset_drift - gamma;

  double pd_fp_rn = first_passage_pd(v0, k0, sigma_v, nu_rn, horizon_years);
  const double pd_fp_phys = first_passage_pd(v0, k0, sigma_v, nu_phys, horizon_years);

  if (std::isfinite(merton_pd_rn) && gamma == risk_free_rate) {
    pd_fp_rn = std::max(pd_fp_rn, std::min(1.0, merton_pd_rn));
  } else if (std::isfinite(merton_pd_rn) &&
             std::abs(gamma - risk_free_rate) <= 1e-12) {
    pd_fp_rn = std::max(pd_fp_rn, std::min(1.0, merton_pd_rn));
  }

  double dd_eq = 50.0;
  if (pd_fp_rn <= 0.0) {
    dd_eq = 50.0;
  } else if (pd_fp_rn >= 1.0) {
    dd_eq = -50.0;
  } else {
    const double dd_raw = -math::norm_inv_cdf(pd_fp_rn);
    dd_eq = std::isfinite(dd_raw) ? std::clamp(dd_raw, -50.0, 50.0) : 50.0;
  }

  const double rf_debt_pv = default_point * std::exp(-risk_free_rate * horizon_years);
  double b0_bc = 0.0;
  double spread_dec = 0.0;
  if (already_breached) {
    b0_bc = std::max(1e-12 * rf_debt_pv, std::min((1.0 - lgd) * rf_debt_pv, v0));
    const double b_ratio = std::clamp(b0_bc / rf_debt_pv, 1e-15, 1.0);
    spread_dec = std::max(0.0, -std::log(b_ratio) / horizon_years);
  } else {
    const double loss_frac = std::clamp(lgd * pd_fp_rn, 0.0, 1.0 - 1e-15);
    b0_bc = rf_debt_pv * (1.0 - loss_frac);
    spread_dec = std::max(0.0, -std::log1p(-loss_frac) / horizon_years);
  }

  const double spread_bps = spread_dec * 10000.0;
  const double uplift = (std::isfinite(merton_pd_rn) && merton_pd_rn > 1e-300)
                            ? (pd_fp_rn / merton_pd_rn)
                            : 1.0;

  return BlackCoxResult{
      .barrier_k0 = k0,
      .barrier_growth_rate = gamma,
      .recovery_rate = rec,
      .pd_fp_rn = pd_fp_rn,
      .pd_fp_physical = pd_fp_phys,
      .dd_equivalent_rn = dd_eq,
      .implied_debt_value = b0_bc,
      .implied_spread_decimal = spread_dec,
      .implied_spread_bps = spread_bps,
      .pd_uplift_ratio = uplift,
      .already_breached = already_breached,
  };
}

}  // namespace credit
