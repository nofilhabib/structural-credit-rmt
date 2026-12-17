#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

#include "credit/black_cox.hpp"
#include "credit/copula_mc.hpp"
#include "credit/math_utils.hpp"
#include "credit/merton_solver.hpp"
#include "credit/rmt_denoiser.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

void generate_observable_from_truth(double v0_true,
                                    double sigma_v_true,
                                    double d,
                                    double r,
                                    double t,
                                    double& e0_out,
                                    double& sigma_e_out) {
  const double sqrt_t = std::sqrt(t);
  const double d1 =
      (std::log(v0_true / d) + (r + 0.5 * sigma_v_true * sigma_v_true) * t) /
      (sigma_v_true * sqrt_t);
  const double d2 = d1 - sigma_v_true * sqrt_t;
  const double n1 = credit::math::norm_cdf(d1);
  const double n2 = credit::math::norm_cdf(d2);
  e0_out = v0_true * n1 - d * std::exp(-r * t) * n2;
  sigma_e_out = (v0_true / e0_out) * n1 * sigma_v_true;
}

Eigen::MatrixXd build_spiked_sample_corr(int n,
                                         int t_obs,
                                         int n_factors,
                                         double factor_loading,
                                         std::uint64_t seed,
                                         Eigen::MatrixXd* out_true_corr = nullptr) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> norm01(0.0, 1.0);

  Eigen::MatrixXd B = Eigen::MatrixXd::Zero(n, n_factors);
  for (int i = 0; i < n; ++i) {
    const int primary_k = i % n_factors;
    for (int k = 0; k < n_factors; ++k) {
      B(i, k) = (k == primary_k) ? factor_loading : 0.15 * factor_loading;
    }
  }
  // Ensure strict unit diagonal in true correlation matrix Sigma = B B^T + D_eps
  Eigen::MatrixXd true_corr = B * B.transpose();
  Eigen::VectorXd diag = true_corr.diagonal();
  const double max_row_var = diag.maxCoeff();
  if (max_row_var >= 0.90) {
    B *= std::sqrt(0.80 / max_row_var);
    true_corr = B * B.transpose();
  }
  Eigen::VectorXd idio_std = (Eigen::VectorXd::Ones(n) - true_corr.diagonal()).cwiseSqrt();
  true_corr += idio_std.asDiagonal() * idio_std.asDiagonal();
  true_corr.diagonal().setOnes();
  if (out_true_corr) {
    *out_true_corr = true_corr;
  }

  Eigen::MatrixXd returns(t_obs, n);
  for (int t = 0; t < t_obs; ++t) {
    Eigen::VectorXd f(n_factors);
    for (int k = 0; k < n_factors; ++k) {
      f(k) = norm01(rng);
    }
    Eigen::VectorXd eps(n);
    for (int i = 0; i < n; ++i) {
      eps(i) = idio_std(i) * norm01(rng);
    }
    returns.row(t) = (B * f + eps).transpose();
  }

  // Standardize columns and compute sample correlation
  Eigen::RowVectorXd mean = returns.colwise().mean();
  returns.rowwise() -= mean;
  Eigen::MatrixXd cov = (returns.transpose() * returns) / static_cast<double>(t_obs - 1);
  Eigen::VectorXd inv_sd = cov.diagonal().cwiseSqrt().cwiseInverse();
  Eigen::MatrixXd sample_corr = inv_sd.asDiagonal() * cov * inv_sd.asDiagonal();
  sample_corr = 0.5 * (sample_corr + sample_corr.transpose());
  sample_corr.diagonal().setOnes();
  return sample_corr;
}

}  // namespace

TEST_CASE("Math utilities match analytical identities and asymptotic tails", "[math]") {
  // Asymptotic Mills-ratio continuity at x = 25 and tail stability up to x = 100
  const double direct_25 = std::log(credit::math::norm_sf(25.0));
  const double asymp_25 = credit::math::log_norm_sf(25.0001);
  REQUIRE(std::isfinite(direct_25));
  REQUIRE(std::isfinite(asymp_25));
  REQUIRE_THAT(asymp_25, WithinRel(direct_25, 1e-4));

  const double log_sf_80 = credit::math::log_norm_sf(80.0);
  REQUIRE(std::isfinite(log_sf_80));
  REQUIRE(log_sf_80 < -3200.0);

  // norm_inv_cdf round-trip
  for (double p : {1e-12, 1e-6, 0.01, 0.25, 0.5, 0.99, 1.0 - 1e-9}) {
    const double z = credit::math::norm_inv_cdf(p);
    REQUIRE_THAT(credit::math::norm_cdf(z), WithinRel(p, 1e-12));
  }

  // Student-t CDF / inverse CDF round-trip for df = 4 and df = 7.5
  for (double df : {2.0, 4.0, 7.5}) {
    for (double p : {1e-5, 0.005, 0.01, 0.1, 0.5, 0.95, 0.999}) {
      const double t = credit::math::student_t_inv_cdf(p, df);
      const double p_back = credit::math::student_t_cdf(t, df);
      REQUIRE_THAT(p_back, WithinRel(p, 1e-11));
    }
  }
}

TEST_CASE("Merton solver exact round-trip across fortress, distressed, and short/long horizons",
          "[merton]") {
  struct Regime {
    double v0;
    double sigma_v;
    double d;
    double r;
    double t;
  };
  const std::vector<Regime> cases = {
      {3.5e12, 0.22, 8.5e10, 0.043, 1.0},    // Fortress mega-cap (DD > 15)
      {1.2e11, 0.18, 1.0e8, 0.04, 1.0},      // Ultra-fortress (DD > 35)
      {6.0e10, 0.28, 3.0e10, 0.045, 1.0},    // Investment-grade benchmark
      {3.0e10, 0.35, 2.7e10, 0.05, 1.0},     // High-yield leveraged
      {2.0e10, 0.45, 2.3e10, 0.05, 1.0},     // Distressed (V0 < D!)
      {8.0e10, 0.25, 4.5e10, 0.035, 0.25},   // Short tenor 3M
      {8.0e10, 0.25, 4.5e10, 0.045, 5.0},    // Long tenor 5Y
  };

  for (const auto& c : cases) {
    double e0 = 0.0, sigma_e = 0.0;
    generate_observable_from_truth(c.v0, c.sigma_v, c.d, c.r, c.t, e0, sigma_e);

    credit::MertonInput inp;
    inp.equity_value = e0;
    inp.equity_vol = sigma_e;
    inp.default_point = c.d;
    inp.risk_free_rate = c.r;
    inp.horizon_years = c.t;

    const auto res = credit::solve_merton(inp);
    REQUIRE(res.solver_converged);
    REQUIRE(res.residual_norm < 1e-10);
    REQUIRE_THAT(res.v0, WithinRel(c.v0, 1e-10));
    REQUIRE_THAT(res.sigma_v, WithinRel(c.sigma_v, 1e-10));
    REQUIRE(res.put_call_parity_error < 1e-10);
    REQUIRE(std::isfinite(res.implied_spread_bps));
    REQUIRE(std::isfinite(res.black_cox.pd_fp_rn));
    REQUIRE(res.black_cox.pd_fp_rn >= res.pd_risk_neutral);
  }
}

TEST_CASE("Merton solver scale invariance, zero-debt limit, and analytical Greeks", "[merton]") {
  credit::MertonInput base;
  base.equity_value = 50.0;
  base.equity_vol = 0.42;
  base.default_point = 35.0;
  base.risk_free_rate = 0.042;
  base.horizon_years = 1.0;

  credit::MertonInput scaled = base;
  scaled.equity_value *= 1e9;
  scaled.default_point *= 1e9;

  const auto r1 = credit::solve_merton(base);
  const auto r2 = credit::solve_merton(scaled);
  REQUIRE(r1.solver_converged);
  REQUIRE(r2.solver_converged);
  REQUIRE_THAT(r2.v0 / 1e9, WithinRel(r1.v0, 1e-11));
  REQUIRE_THAT(r2.sigma_v, WithinRel(r1.sigma_v, 1e-11));
  REQUIRE_THAT(r2.implied_spread_bps, WithinRel(r1.implied_spread_bps, 1e-10));

  // Analytical zero-debt & near-zero-debt limits
  credit::MertonInput zero_d = base;
  zero_d.default_point = 0.0;
  const auto rz = credit::solve_merton(zero_d);
  REQUIRE(rz.solver_converged);
  REQUIRE(rz.iterations == 0);
  REQUIRE_THAT(rz.v0, WithinRel(base.equity_value, 1e-12));
  REQUIRE_THAT(rz.sigma_v, WithinRel(base.equity_vol, 1e-12));
  REQUIRE(rz.implied_spread_bps == 0.0);

  // Finite-difference verification of equity_delta, debt_delta, spread elasticities
  const double eps_v = r1.v0 * 1e-5;
  auto price_e_b = [&](double v, double sv) {
    const double d1 =
        (std::log(v / base.default_point) + (base.risk_free_rate + 0.5 * sv * sv) * base.horizon_years) /
        (sv * std::sqrt(base.horizon_years));
    const double d2 = d1 - sv * std::sqrt(base.horizon_years);
    const double pv_d = base.default_point * std::exp(-base.risk_free_rate * base.horizon_years);
    const double eq = v * credit::math::norm_cdf(d1) - pv_d * credit::math::norm_cdf(d2);
    const double debt = v - eq;
    const double spread_bps = (-std::log(debt / pv_d) / base.horizon_years) * 10000.0;
    return std::array<double, 3>{eq, debt, spread_bps};
  };
  const auto up_v = price_e_b(r1.v0 + eps_v, r1.sigma_v);
  const auto dn_v = price_e_b(r1.v0 - eps_v, r1.sigma_v);
  const double fd_delta_e = (up_v[0] - dn_v[0]) / (2.0 * eps_v);
  const double fd_delta_b = (up_v[1] - dn_v[1]) / (2.0 * eps_v);
  const double fd_elast_bps =
      ((up_v[2] - dn_v[2]) / (2.0 * 1e-5)) * 0.01;  // per +1% dV/V

  REQUIRE_THAT(r1.greeks.equity_delta, WithinRel(fd_delta_e, 1e-6));
  REQUIRE_THAT(r1.greeks.debt_delta, WithinRel(fd_delta_b, 1e-6));
  REQUIRE_THAT(r1.greeks.spread_elasticity_asset_bps, WithinRel(fd_elast_bps, 1e-5));

  const double eps_s = 1e-5;
  const auto up_s = price_e_b(r1.v0, r1.sigma_v + eps_s);
  const auto dn_s = price_e_b(r1.v0, r1.sigma_v - eps_s);
  const double fd_vega_bps = ((up_s[2] - dn_s[2]) / (2.0 * eps_s)) * 0.01;
  REQUIRE_THAT(r1.greeks.spread_vega_bps_per_pct, WithinRel(fd_vega_bps, 1e-5));
}

TEST_CASE("Batch panel solver parity with scalar solver", "[merton][batch]") {
  constexpr std::size_t n = 4096;
  std::vector<double> e0(n), se(n), d(n), r(n), t(n);
  std::mt19937_64 rng(123);
  std::uniform_real_distribution<double> u_e(1e9, 1e12);
  std::uniform_real_distribution<double> u_vol(0.15, 0.90);
  std::uniform_real_distribution<double> u_lev(0.05, 1.40);
  std::uniform_real_distribution<double> u_r(0.01, 0.06);
  std::uniform_real_distribution<double> u_t(0.5, 3.0);

  for (std::size_t i = 0; i < n; ++i) {
    e0[i] = u_e(rng);
    se[i] = u_vol(rng);
    d[i] = e0[i] * u_lev(rng);
    r[i] = u_r(rng);
    t[i] = u_t(rng);
  }

  std::vector<double> bv0(n), bsv(n), bd1(n), bd2(n), bdd(n), bpd(n), bs(n), bcd(n), bcs(n), bed(n), bbd(n), br(n);
  std::vector<std::uint8_t> bconv(n);
  credit::PanelBatchOutput out{
      .v0 = bv0.data(),
      .sigma_v = bsv.data(),
      .d1 = bd1.data(),
      .d2 = bd2.data(),
      .dd_risk_neutral = bdd.data(),
      .pd_risk_neutral = bpd.data(),
      .implied_spread_bps = bs.data(),
      .black_cox_pd_rn = bcd.data(),
      .black_cox_spread_bps = bcs.data(),
      .equity_delta = bed.data(),
      .debt_delta = bbd.data(),
      .residual_norm = br.data(),
      .converged = bconv.data(),
  };

  credit::solve_panel_batch(e0.data(), se.data(), d.data(), r.data(), t.data(), n, out, true, 0.40);

  for (std::size_t i = 0; i < n; i += 31) {
    credit::MertonInput inp;
    inp.equity_value = e0[i];
    inp.equity_vol = se[i];
    inp.default_point = d[i];
    inp.risk_free_rate = r[i];
    inp.horizon_years = t[i];
    inp.asset_drift_override = r[i];
    const auto sc = credit::solve_merton(inp, true);
    REQUIRE(bconv[i] == 1);
    REQUIRE(sc.solver_converged);
    REQUIRE_THAT(bv0[i], WithinRel(sc.v0, 1e-12));
    REQUIRE_THAT(bsv[i], WithinRel(sc.sigma_v, 1e-12));
    REQUIRE_THAT(bcd[i], WithinRel(sc.black_cox.pd_fp_rn, 1e-12));
  }
}

TEST_CASE("Black-Cox first-passage bounds and DD > 40 stability", "[black_cox]") {
  // Already breached barrier
  const auto breached = credit::compute_black_cox(90.0, 0.30, 100.0, 0.04, 0.07, 1.0, 0.04, 0.40);
  REQUIRE(breached.already_breached);
  REQUIRE(breached.pd_fp_rn == 1.0);
  REQUIRE(breached.implied_spread_bps > 0.0);

  // Extreme fortress (DD > 40): zero NaN / overflow in Term 2
  const auto fort = credit::compute_black_cox(1e12, 0.15, 5e8, 0.04, 0.08, 1.0, 0.04, 0.40);
  REQUIRE(std::isfinite(fort.pd_fp_rn));
  REQUIRE(std::isfinite(fort.implied_spread_bps));
  REQUIRE(fort.pd_fp_rn >= 0.0);
  REQUIRE(fort.pd_fp_rn < 1e-12);

  // Sweep verifying PD_BlackCox >= PD_Merton when gamma == r
  for (int i = 0; i < 40; ++i) {
    const double v0 = 105.0 + 10.0 * static_cast<double>(i);
    const double d = 100.0;
    const double r = 0.04;
    const double sv = 0.25;
    const double t = 1.0;
    const double d2 = (std::log(v0 / d) + (r - 0.5 * sv * sv) * t) / (sv * std::sqrt(t));
    const double m_pd = credit::math::norm_sf(d2);
    const auto bc = credit::compute_black_cox(v0, sv, d, r, r + 0.04, t, r, 0.40, m_pd);
    REQUIRE(bc.pd_fp_rn >= m_pd);
    REQUIRE(bc.pd_uplift_ratio >= 1.0);
  }
}

TEST_CASE("RMT Marchenko-Pastur denoiser preserves signals and reduces Wishart noise", "[rmt]") {
  // 1. Pure Wishart matrix (no factor structure, N=60, T=120 => q=0.5)
  Eigen::MatrixXd dummy_true;
  const Eigen::MatrixXd pure_wishart = build_spiked_sample_corr(60, 120, 1, 0.0, 99, &dummy_true);
  const auto res_pure = credit::denoise_correlation_rmt(pure_wishart, 120);
  REQUIRE(res_pure.q_ratio == 0.5);
  REQUIRE(res_pure.num_signal_modes <= 1);
  REQUIRE(res_pure.condition_number_denoised < res_pure.condition_number_raw);

  // 2. Spiked 3-factor model (N=80, T=160 => q=0.5)
  Eigen::MatrixXd true_corr;
  const Eigen::MatrixXd spiked_sample = build_spiked_sample_corr(80, 160, 3, 0.60, 42, &true_corr);
  const auto res_spiked = credit::denoise_correlation_rmt(spiked_sample, 160);

  REQUIRE(res_spiked.num_signal_modes == 3);
  REQUIRE(res_spiked.num_noise_modes == 77);
  REQUIRE(res_spiked.denoised_corr.isApprox(res_spiked.denoised_corr.transpose(), 1e-12));
  for (int i = 0; i < 80; ++i) {
    REQUIRE_THAT(res_spiked.denoised_corr(i, i), WithinAbs(1.0, 1e-12));
  }
  REQUIRE(res_spiked.denoised_eigenvalues(79) >= 1e-6 - 1e-12);

  // Denoised correlation matrix should be closer to true population correlation than noisy sample corr
  const double err_raw = (spiked_sample - true_corr).norm();
  const double err_den = (res_spiked.denoised_corr - true_corr).norm();
  REQUIRE(err_den < err_raw);
}

TEST_CASE("Copula Monte Carlo: Sobol uniformity, Student-t tail dominance, and IS variance reduction",
          "[copula]") {
  // Check 1D and 2D Sobol sequence coverage
  constexpr int n_sob = 256;
  std::array<double, 32> sum{};
  std::array<double, 32> pt{};
  for (int i = 1; i <= n_sob; ++i) {
    credit::sobol_point(static_cast<std::uint64_t>(i), 32, pt.data());
    for (int d = 0; d < 32; ++d) {
      sum[d] += pt[d];
    }
  }
  for (int d = 0; d < 32; ++d) {
    REQUIRE_THAT(sum[d] / static_cast<double>(n_sob), WithinAbs(0.5, 0.02));
  }

  // Portfolio setup: M=30 IG credits with moderate PD and positive correlation
  constexpr int m = 30;
  std::vector<double> notionals(m, 10.0e6);
  std::vector<double> recoveries(m, 0.40);
  std::vector<double> pds(m);
  double exact_el = 0.0;
  for (int i = 0; i < m; ++i) {
    pds[i] = 0.005 + 0.0004 * static_cast<double>(i);  // 0.5% to 1.66%
    exact_el += notionals[i] * (1.0 - recoveries[i]) * pds[i];
  }
  Eigen::MatrixXd corr = Eigen::MatrixXd::Constant(m, m, 0.35);
  corr.diagonal().setOnes();

  // Compare Gaussian vs Student-t under Importance Sampling
  credit::CopulaConfig cfg_g;
  cfg_g.copula = credit::CopulaType::Gaussian;
  cfg_g.sampling = credit::SamplingScheme::ImportanceSampling;
  cfg_g.num_trials = 20000;
  cfg_g.seed = 42;
  const auto res_g = credit::simulate_copula_var(notionals, recoveries, pds, corr, cfg_g);

  credit::CopulaConfig cfg_t = cfg_g;
  cfg_t.copula = credit::CopulaType::StudentT;
  cfg_t.t_df = 4.0;
  const auto res_t = credit::simulate_copula_var(notionals, recoveries, pds, corr, cfg_t);

  // Student-t fat-tail contagion produces higher 99% ES than Gaussian copula
  REQUIRE(res_t.es_99 > res_g.es_99);

  // Unbiasedness of Expected Loss under Importance Sampling
  REQUIRE_THAT(res_g.expected_loss, WithinRel(exact_el, 0.04));
  REQUIRE_THAT(res_t.expected_loss, WithinRel(exact_el, 0.04));

  // Euler component ES99 allocation adds up cleanly to total ES99
  const double comp_sum_t =
      std::accumulate(res_t.component_es_99.begin(), res_t.component_es_99.end(), 0.0);
  REQUIRE_THAT(comp_sum_t, WithinRel(res_t.es_99, 1e-9));

  // Multi-seed variance reduction check: Importance Sampling beats Antithetic PRNG on 99% ES std
  constexpr int n_seeds = 16;
  std::vector<double> es_prng(n_seeds), es_is(n_seeds);
  for (int s = 0; s < n_seeds; ++s) {
    credit::CopulaConfig c_prng;
    c_prng.copula = credit::CopulaType::StudentT;
    c_prng.sampling = credit::SamplingScheme::PseudoRandomAntithetic;
    c_prng.num_trials = 8000;
    c_prng.seed = 1000 + static_cast<std::uint64_t>(s);
    es_prng[s] = credit::simulate_copula_var(notionals, recoveries, pds, corr, c_prng).es_99;

    credit::CopulaConfig c_is = c_prng;
    c_is.sampling = credit::SamplingScheme::ImportanceSampling;
    es_is[s] = credit::simulate_copula_var(notionals, recoveries, pds, corr, c_is).es_99;
  }

  auto mean_std = [](const std::vector<double>& v) {
    const double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double ss = 0.0;
    for (double x : v) ss += (x - mean) * (x - mean);
    return std::pair<double, double>{mean, std::sqrt(ss / static_cast<double>(v.size() - 1))};
  };
  const auto [m_prng, sd_prng] = mean_std(es_prng);
  const auto [m_is, sd_is] = mean_std(es_is);
  REQUIRE_THAT(m_is, WithinRel(m_prng, 0.05));
  REQUIRE(sd_is < 0.70 * sd_prng);
}
