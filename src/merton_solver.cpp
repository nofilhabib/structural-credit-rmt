#include "credit/merton_solver.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#if CREDIT_HAS_OPENMP
#include <omp.h>
#endif

#include "credit/math_utils.hpp"

namespace credit {

namespace {

struct RawSolve {
  double v0{0.0};
  double sigma_v{0.0};
  double residual_norm{0.0};
  int iterations{0};
  bool converged{false};
};

struct EvalState {
  double v{0.0};
  double sigma{0.0};
  double d1{0.0};
  double d2{0.0};
  double n1{0.0};
  double n2{0.0};
  Eigen::Vector2d f{};
  double norm2{0.0};
};

inline EvalState eval_state(double u,
                            double w,
                            double ln_delta,
                            double disc_delta,
                            double r,
                            double t,
                            double sqrt_t,
                            double inv_sqrt_t,
                            double sigma_e) noexcept {
  u = std::clamp(u, -50.0, 50.0);
  w = std::clamp(w, -15.0, 5.0);
  const double v = std::exp(u);
  const double sigma = std::exp(w);
  const double d1 = (u - ln_delta + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t);
  const double d2 = d1 - sigma * sqrt_t;
  const double n1 = math::norm_cdf(d1);
  const double n2 = math::norm_cdf(d2);
  EvalState st;
  st.v = v;
  st.sigma = sigma;
  st.d1 = d1;
  st.d2 = d2;
  st.n1 = n1;
  st.n2 = n2;
  st.f(0) = v * n1 - disc_delta * n2 - 1.0;
  st.f(1) = v * sigma * n1 - sigma_e;
  st.norm2 = st.f.squaredNorm();
  (void)inv_sqrt_t;
  return st;
}

inline Eigen::Matrix2d jac_from_state(const EvalState& st,
                                      double sqrt_t,
                                      double inv_sqrt_t) noexcept {
  const double phi1 = math::norm_pdf(st.d1);
  const double vs = st.v * st.sigma;
  Eigen::Matrix2d jac;
  jac(0, 0) = st.v * st.n1;
  jac(0, 1) = vs * phi1 * sqrt_t;
  jac(1, 0) = vs * st.n1 + (st.v * phi1) * inv_sqrt_t;
  jac(1, 1) = vs * (st.n1 - st.d2 * phi1);
  return jac;
}

inline bool run_newton_lm_from_start(double u0,
                                     double w0,
                                     double ln_delta,
                                     double disc_delta,
                                     double r,
                                     double t,
                                     double sqrt_t,
                                     double sigma_e,
                                     double& best_u,
                                     double& best_w,
                                     double& best_norm,
                                     int& total_iters) noexcept {
  double u = std::clamp(u0, -50.0, 50.0);
  double w = std::clamp(w0, -15.0, 5.0);
  double lambda = 1e-10;
  const double inv_sqrt_t = 1.0 / sqrt_t;

  EvalState st = eval_state(u, w, ln_delta, disc_delta, r, t, sqrt_t, inv_sqrt_t, sigma_e);

  constexpr int kMaxIter = 60;
  for (int iter = 0; iter < kMaxIter; ++iter) {
    ++total_iters;
    const double cur_norm = std::sqrt(st.norm2);
    if (!std::isfinite(cur_norm)) {
      return false;
    }
    if (cur_norm < best_norm) {
      best_norm = cur_norm;
      best_u = u;
      best_w = w;
    }
    if (cur_norm < 1e-12) {
      return true;
    }

    const Eigen::Matrix2d jac = jac_from_state(st, sqrt_t, inv_sqrt_t);
    const double det = jac(0, 0) * jac(1, 1) - jac(0, 1) * jac(1, 0);
    Eigen::Vector2d step;
    bool use_lm = (std::abs(det) < 1e-18 || !std::isfinite(det));
    if (!use_lm) {
      const double inv_det = 1.0 / det;
      step(0) = -(jac(1, 1) * st.f(0) - jac(0, 1) * st.f(1)) * inv_det;
      step(1) = -(-jac(1, 0) * st.f(0) + jac(0, 0) * st.f(1)) * inv_det;
      if (!step.allFinite() || step.squaredNorm() > 100.0) {
        use_lm = true;
      }
    }

    bool accepted = false;
    if (!use_lm) {
      double alpha = 1.0;
      for (int ls = 0; ls < 8; ++ls) {
        const double un = std::clamp(u + alpha * step(0), -50.0, 50.0);
        const double wn = std::clamp(w + alpha * step(1), -15.0, 5.0);
        EvalState next_st =
            eval_state(un, wn, ln_delta, disc_delta, r, t, sqrt_t, inv_sqrt_t, sigma_e);
        if (std::isfinite(next_st.norm2) && next_st.norm2 < (1.0 - 1e-4 * alpha) * st.norm2) {
          u = un;
          w = wn;
          st = next_st;
          lambda = std::max(1e-12, lambda * 0.3);
          accepted = true;
          break;
        }
        alpha *= 0.5;
      }
    }

    if (!accepted) {
      const Eigen::Matrix2d jtj = jac.transpose() * jac;
      const Eigen::Vector2d g = jac.transpose() * st.f;
      for (int lm_try = 0; lm_try < 10; ++lm_try) {
        Eigen::Matrix2d a = jtj;
        a(0, 0) += lambda * std::max(1.0, jtj(0, 0));
        a(1, 1) += lambda * std::max(1.0, jtj(1, 1));
        const double adet = a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0);
        if (std::abs(adet) > 1e-24) {
          const double inv_adet = 1.0 / adet;
          Eigen::Vector2d dx;
          dx(0) = -(a(1, 1) * g(0) - a(0, 1) * g(1)) * inv_adet;
          dx(1) = -(-a(1, 0) * g(0) + a(0, 0) * g(1)) * inv_adet;
          const double un = std::clamp(u + dx(0), -50.0, 50.0);
          const double wn = std::clamp(w + dx(1), -15.0, 5.0);
          EvalState next_st =
              eval_state(un, wn, ln_delta, disc_delta, r, t, sqrt_t, inv_sqrt_t, sigma_e);
          if (std::isfinite(next_st.norm2) && next_st.norm2 < st.norm2) {
            u = un;
            w = wn;
            st = next_st;
            lambda = std::max(1e-12, lambda * 0.5);
            accepted = true;
            break;
          }
        }
        lambda = std::min(1e8, lambda * 4.0);
      }
    }

    if (!accepted) {
      break;
    }
  }

  const double n_end = std::sqrt(st.norm2);
  if (std::isfinite(n_end) && n_end < best_norm) {
    best_norm = n_end;
    best_u = u;
    best_w = w;
  }
  return best_norm < 1e-10;
}

inline RawSolve solve_core_numeric(double e0,
                                   double sigma_e,
                                   double d,
                                   double r,
                                   double t) noexcept {
  const double delta = d / e0;
  const double ln_delta = std::log(delta);
  const double sqrt_t = std::sqrt(t);
  const double disc_delta = delta * std::exp(-r * t);

  const double v_init = e0 + d;
  const double sigma_init = std::max(1e-4, sigma_e * (e0 / v_init));

  const std::array<std::pair<double, double>, 4> starts = {{
      {std::log(v_init / e0), std::log(sigma_init)},
      {std::log((e0 + d * std::exp(-r * t)) / e0), std::log(std::max(1e-4, sigma_e * 0.5))},
      {std::log((e0 + 0.5 * d) / e0), std::log(std::max(1e-4, sigma_e * 0.8))},
      {std::log(std::max(1.05, 0.9 * delta)), std::log(std::max(1e-4, sigma_e * 0.35))},
  }};

  double best_u = starts[0].first;
  double best_w = starts[0].second;
  double best_norm = std::numeric_limits<double>::infinity();
  int total_iters = 0;

  for (const auto& [u0, w0] : starts) {
    if (run_newton_lm_from_start(u0, w0, ln_delta, disc_delta, r, t, sqrt_t, sigma_e,
                                 best_u, best_w, best_norm, total_iters)) {
      break;
    }
    if (best_norm < 1e-10) {
      break;
    }
  }

  const double v0 = e0 * std::exp(std::clamp(best_u, -50.0, 50.0));
  const double sigma_v = std::exp(std::clamp(best_w, -15.0, 5.0));
  const bool converged =
      (best_norm < 1e-8) && std::isfinite(v0) && std::isfinite(sigma_v) && v0 > 0.0 && sigma_v > 0.0;

  return RawSolve{
      .v0 = v0,
      .sigma_v = sigma_v,
      .residual_norm = best_norm,
      .iterations = total_iters,
      .converged = converged,
  };
}

}  // namespace

MertonGreeks compute_merton_greeks(double v0,
                                   double /*sigma_v*/,
                                   double default_point,
                                   double horizon_years,
                                   double equity_value,
                                   double implied_debt_value,
                                   double d1) noexcept {
  if (default_point <= 0.0 || v0 <= 0.0 || (default_point / std::max(v0, 1e-12)) < 1e-10) {
    return MertonGreeks{};
  }
  const double delta_e = math::norm_cdf(d1);
  const double delta_b = math::norm_sf(d1);
  const double phi1 = math::norm_pdf(d1);

  double spread_elast_bps = 0.0;
  double spread_vega_bps = 0.0;
  if (implied_debt_value > 1e-12 && horizon_years > 0.0) {
    const double d_spread_d_ln_v = -(v0 * delta_b) / (horizon_years * implied_debt_value);
    spread_elast_bps = d_spread_d_ln_v * 0.01 * 10000.0;

    const double d_spread_d_sigma = (v0 * phi1) / (std::sqrt(horizon_years) * implied_debt_value);
    spread_vega_bps = d_spread_d_sigma * 0.01 * 10000.0;
  }

  double hedge_1m = 0.0;
  if (implied_debt_value > 1e-12 && delta_e > 1e-15) {
    hedge_1m = -1e6 * (delta_b / delta_e) * (equity_value / implied_debt_value);
  }

  return MertonGreeks{
      .equity_delta = delta_e,
      .debt_delta = delta_b,
      .spread_elasticity_asset_bps = spread_elast_bps,
      .spread_vega_bps_per_pct = spread_vega_bps,
      .hedge_ratio_per_1m_debt = hedge_1m,
  };
}

MertonResult solve_merton(const MertonInput& input, bool compute_bc) {
  if (!(input.equity_value > 0.0) || !std::isfinite(input.equity_value)) {
    throw std::invalid_argument("equity_value must be finite and > 0");
  }
  if (!(input.equity_vol > 0.0) || !std::isfinite(input.equity_vol)) {
    throw std::invalid_argument("equity_vol must be finite and > 0");
  }
  if (!(input.horizon_years > 0.0) || !std::isfinite(input.horizon_years)) {
    throw std::invalid_argument("horizon_years must be finite and > 0");
  }
  if (input.default_point < 0.0 || !std::isfinite(input.default_point)) {
    throw std::invalid_argument("default_point must be finite and >= 0");
  }

  const double e0 = input.equity_value;
  const double sigma_e = input.equity_vol;
  const double d = input.default_point;
  const double r = input.risk_free_rate;
  const double t = input.horizon_years;

  const double drift_zero = std::isnan(input.asset_drift_override)
                                ? (r + input.equity_risk_premium)
                                : input.asset_drift_override;

  if (d <= 0.0 || (d / e0) < 1e-10) {
    MertonResult res;
    res.v0 = e0;
    res.sigma_v = sigma_e;
    res.asset_drift = drift_zero;
    res.solver_converged = true;
    res.greeks = compute_merton_greeks(e0, sigma_e, 0.0, t, e0, 0.0, 50.0);
    if (compute_bc) {
      res.black_cox = compute_black_cox(e0, sigma_e, 0.0, r, drift_zero, t,
                                        input.barrier_growth_rate, input.recovery_rate, 0.0);
    }
    return res;
  }

  const RawSolve sol = solve_core_numeric(e0, sigma_e, d, r, t);
  const double v0 = sol.v0;
  const double sigma_v = sol.sigma_v;
  const double sqrt_t = std::sqrt(t);
  const double d1 = (std::log(v0 / d) + (r + 0.5 * sigma_v * sigma_v) * t) / (sigma_v * sqrt_t);
  const double d2 = d1 - sigma_v * sqrt_t;
  const double dd_rn = d2;
  const double pd_rn = math::norm_sf(d2);

  double asset_drift = input.asset_drift_override;
  if (std::isnan(asset_drift)) {
    const double equity_share = std::min(1.0, e0 / v0);
    asset_drift = r + input.equity_risk_premium * equity_share;
  }
  const double dd_phys =
      (std::log(v0 / d) + (asset_drift - 0.5 * sigma_v * sigma_v) * t) / (sigma_v * sqrt_t);
  const double pd_phys = math::norm_sf(dd_phys);

  const double rf_debt_pv = d * std::exp(-r * t);
  double b0 = 0.0;
  double spread_dec = 0.0;
  if (d2 > 0.0) {
    double put_ratio = math::norm_sf(d2) - (v0 / rf_debt_pv) * math::norm_sf(d1);
    put_ratio = std::clamp(put_ratio, 0.0, 1.0 - 1e-15);
    b0 = rf_debt_pv * (1.0 - put_ratio);
    spread_dec = std::max(0.0, -std::log1p(-put_ratio) / t);
  } else {
    double b_ratio = (v0 / rf_debt_pv) * math::norm_cdf(-d1) + math::norm_cdf(d2);
    b_ratio = std::clamp(b_ratio, 1e-300, 1.0);
    b0 = rf_debt_pv * b_ratio;
    spread_dec = std::max(0.0, -std::log(b_ratio) / t);
  }

  MertonResult res;
  res.v0 = v0;
  res.sigma_v = sigma_v;
  res.d1 = d1;
  res.d2 = d2;
  res.dd_risk_neutral = dd_rn;
  res.dd_physical = dd_phys;
  res.pd_risk_neutral = pd_rn;
  res.pd_physical = pd_phys;
  res.asset_drift = asset_drift;
  res.implied_debt_value = b0;
  res.risk_free_debt_pv = rf_debt_pv;
  res.implied_spread_decimal = spread_dec;
  res.implied_spread_bps = spread_dec * 10000.0;
  res.leverage_ratio = d / v0;
  res.equity_to_asset_vol_ratio = sigma_e / sigma_v;
  res.put_call_parity_error = std::abs(v0 - (e0 + b0)) / v0;
  res.solver_converged = sol.converged;
  res.iterations = sol.iterations;
  res.residual_norm = sol.residual_norm;
  res.greeks = compute_merton_greeks(v0, sigma_v, d, t, e0, b0, d1);
  if (compute_bc) {
    res.black_cox = compute_black_cox(v0, sigma_v, d, r, asset_drift, t,
                                      input.barrier_growth_rate, input.recovery_rate, pd_rn);
  }
  return res;
}

void solve_panel_batch(const double* equity_value,
                       const double* equity_vol,
                       const double* default_point,
                       const double* risk_free_rate,
                       const double* horizon_years,
                       std::size_t n,
                       PanelBatchOutput out,
                       bool compute_bc,
                       double recovery_rate,
                       int num_threads) {
  if (n == 0) {
    return;
  }
  if (!equity_value || !equity_vol || !default_point || !risk_free_rate || !horizon_years) {
    throw std::invalid_argument("solve_panel_batch input pointers must be non-null");
  }

#if CREDIT_HAS_OPENMP
  const int eff_threads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#else
  (void)num_threads;
  const int eff_threads = 1;
#endif

  const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(n);

#if CREDIT_HAS_OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_threads) if (count >= 1024 && eff_threads > 1)
#endif
  for (std::ptrdiff_t idx = 0; idx < count; ++idx) {
    const std::size_t i = static_cast<std::size_t>(idx);
    const double e0 = equity_value[i];
    const double sigma_e = equity_vol[i];
    const double d = default_point[i];
    const double r = risk_free_rate[i];
    const double t = horizon_years[i];

    if (!(e0 > 0.0) || !(sigma_e > 0.0) || !(t > 0.0) || d < 0.0 ||
        !std::isfinite(e0) || !std::isfinite(sigma_e) || !std::isfinite(d) ||
        !std::isfinite(r) || !std::isfinite(t)) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      if (out.v0) out.v0[i] = nan;
      if (out.sigma_v) out.sigma_v[i] = nan;
      if (out.d1) out.d1[i] = nan;
      if (out.d2) out.d2[i] = nan;
      if (out.dd_risk_neutral) out.dd_risk_neutral[i] = nan;
      if (out.pd_risk_neutral) out.pd_risk_neutral[i] = nan;
      if (out.implied_spread_bps) out.implied_spread_bps[i] = nan;
      if (out.black_cox_pd_rn) out.black_cox_pd_rn[i] = nan;
      if (out.black_cox_spread_bps) out.black_cox_spread_bps[i] = nan;
      if (out.equity_delta) out.equity_delta[i] = nan;
      if (out.debt_delta) out.debt_delta[i] = nan;
      if (out.residual_norm) out.residual_norm[i] = nan;
      if (out.converged) out.converged[i] = 0;
      continue;
    }

    if (d <= 0.0 || (d / e0) < 1e-10) {
      if (out.v0) out.v0[i] = e0;
      if (out.sigma_v) out.sigma_v[i] = sigma_e;
      if (out.d1) out.d1[i] = 50.0;
      if (out.d2) out.d2[i] = 50.0;
      if (out.dd_risk_neutral) out.dd_risk_neutral[i] = 50.0;
      if (out.pd_risk_neutral) out.pd_risk_neutral[i] = 0.0;
      if (out.implied_spread_bps) out.implied_spread_bps[i] = 0.0;
      if (out.black_cox_pd_rn) out.black_cox_pd_rn[i] = 0.0;
      if (out.black_cox_spread_bps) out.black_cox_spread_bps[i] = 0.0;
      if (out.equity_delta) out.equity_delta[i] = 1.0;
      if (out.debt_delta) out.debt_delta[i] = 0.0;
      if (out.residual_norm) out.residual_norm[i] = 0.0;
      if (out.converged) out.converged[i] = 1;
      continue;
    }

    const RawSolve sol = solve_core_numeric(e0, sigma_e, d, r, t);
    const double v0 = sol.v0;
    const double sigma_v = sol.sigma_v;
    const double sqrt_t = std::sqrt(t);
    const double d1 = (std::log(v0 / d) + (r + 0.5 * sigma_v * sigma_v) * t) / (sigma_v * sqrt_t);
    const double d2 = d1 - sigma_v * sqrt_t;
    const double pd_rn = math::norm_sf(d2);

    const double rf_debt_pv = d * std::exp(-r * t);
    double spread_dec = 0.0;
    if (d2 > 0.0) {
      double put_ratio = pd_rn - (v0 / rf_debt_pv) * math::norm_sf(d1);
      put_ratio = std::clamp(put_ratio, 0.0, 1.0 - 1e-15);
      spread_dec = std::max(0.0, -std::log1p(-put_ratio) / t);
    } else {
      double b_ratio = (v0 / rf_debt_pv) * math::norm_cdf(-d1) + math::norm_cdf(d2);
      b_ratio = std::clamp(b_ratio, 1e-300, 1.0);
      spread_dec = std::max(0.0, -std::log(b_ratio) / t);
    }

    if (out.v0) out.v0[i] = v0;
    if (out.sigma_v) out.sigma_v[i] = sigma_v;
    if (out.d1) out.d1[i] = d1;
    if (out.d2) out.d2[i] = d2;
    if (out.dd_risk_neutral) out.dd_risk_neutral[i] = d2;
    if (out.pd_risk_neutral) out.pd_risk_neutral[i] = pd_rn;
    if (out.implied_spread_bps) out.implied_spread_bps[i] = spread_dec * 10000.0;
    if (out.equity_delta) out.equity_delta[i] = math::norm_cdf(d1);
    if (out.debt_delta) out.debt_delta[i] = math::norm_sf(d1);
    if (out.residual_norm) out.residual_norm[i] = sol.residual_norm;
    if (out.converged) out.converged[i] = sol.converged ? 1 : 0;

    if (compute_bc && (out.black_cox_pd_rn || out.black_cox_spread_bps)) {
      const BlackCoxResult bc = compute_black_cox(
          v0, sigma_v, d, r, r, t, r, recovery_rate, pd_rn);
      if (out.black_cox_pd_rn) out.black_cox_pd_rn[i] = bc.pd_fp_rn;
      if (out.black_cox_spread_bps) out.black_cox_spread_bps[i] = bc.implied_spread_bps;
    }
  }
}

bool has_openmp() noexcept {
#if CREDIT_HAS_OPENMP
  return true;
#else
  return false;
#endif
}

int max_threads() noexcept {
#if CREDIT_HAS_OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

}  // namespace credit
