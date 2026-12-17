#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "credit/black_cox.hpp"
#include "credit/copula_mc.hpp"
#include "credit/merton_solver.hpp"
#include "credit/rmt_denoiser.hpp"

namespace nb = nanobind;

namespace {

using ContigVec = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ContigMat = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> wrap_owned_1d(T* ptr, std::size_t n) {
  nb::capsule owner(ptr, [](void* p) noexcept { delete[] static_cast<T*>(p); });
  std::size_t shape[1] = {n};
  return nb::ndarray<nb::numpy, T, nb::ndim<1>>(ptr, 1, shape, owner);
}

nb::ndarray<nb::numpy, double, nb::ndim<1>> eigen_vec_to_numpy(const Eigen::VectorXd& vec) {
  const std::size_t n = static_cast<std::size_t>(vec.size());
  double* buf = new double[n];
  std::memcpy(buf, vec.data(), n * sizeof(double));
  return wrap_owned_1d<double>(buf, n);
}

nb::ndarray<nb::numpy, double, nb::ndim<1>> std_vec_to_numpy(const std::vector<double>& vec) {
  const std::size_t n = vec.size();
  double* buf = new double[n];
  if (n > 0) {
    std::memcpy(buf, vec.data(), n * sizeof(double));
  }
  return wrap_owned_1d<double>(buf, n);
}

nb::ndarray<nb::numpy, double, nb::ndim<2>> eigen_mat_to_numpy(const Eigen::MatrixXd& mat) {
  const std::size_t rows = static_cast<std::size_t>(mat.rows());
  const std::size_t cols = static_cast<std::size_t>(mat.cols());
  double* buf = new double[rows * cols];
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      buf[i * cols + j] = mat(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
    }
  }
  nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
  std::size_t shape[2] = {rows, cols};
  return nb::ndarray<nb::numpy, double, nb::ndim<2>>(buf, 2, shape, owner);
}

Eigen::MatrixXd numpy_to_eigen_mat(const ContigMat& arr) {
  const std::size_t rows = arr.shape(0);
  const std::size_t cols = arr.shape(1);
  const double* ptr = arr.data();
  Eigen::MatrixXd mat(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      mat(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = ptr[i * cols + j];
    }
  }
  return mat;
}

std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

struct PyRmtDenoiseResult {
  Eigen::MatrixXd denoised_corr;
  Eigen::VectorXd raw_eigenvalues;
  Eigen::VectorXd denoised_eigenvalues;
  double q_ratio{0.0};
  double lambda_plus{0.0};
  double lambda_minus{0.0};
  double bulk_variance{1.0};
  int num_signal_modes{0};
  int num_noise_modes{0};
  double variance_explained_by_signal{0.0};
  double condition_number_raw{1.0};
  double condition_number_denoised{1.0};
};

}  // namespace

NB_MODULE(_credit_core, m) {
  m.doc() = "C++20 / Eigen3 / OpenMP structural credit risk & RMT core";

  nb::class_<credit::BlackCoxResult>(m, "BlackCoxResult")
      .def_ro("barrier_k0", &credit::BlackCoxResult::barrier_k0)
      .def_ro("barrier_growth_rate", &credit::BlackCoxResult::barrier_growth_rate)
      .def_ro("recovery_rate", &credit::BlackCoxResult::recovery_rate)
      .def_ro("pd_fp_rn", &credit::BlackCoxResult::pd_fp_rn)
      .def_ro("pd_fp_physical", &credit::BlackCoxResult::pd_fp_physical)
      .def_ro("dd_equivalent_rn", &credit::BlackCoxResult::dd_equivalent_rn)
      .def_ro("implied_debt_value", &credit::BlackCoxResult::implied_debt_value)
      .def_ro("implied_spread_decimal", &credit::BlackCoxResult::implied_spread_decimal)
      .def_ro("implied_spread_bps", &credit::BlackCoxResult::implied_spread_bps)
      .def_ro("pd_uplift_ratio", &credit::BlackCoxResult::pd_uplift_ratio)
      .def_ro("already_breached", &credit::BlackCoxResult::already_breached)
      .def("__repr__", [](const credit::BlackCoxResult& r) {
        return "<BlackCoxResult pd_fp_rn=" + std::to_string(r.pd_fp_rn) +
               " spread_bps=" + std::to_string(r.implied_spread_bps) + ">";
      });

  nb::class_<credit::MertonGreeks>(m, "MertonGreeks")
      .def_ro("equity_delta", &credit::MertonGreeks::equity_delta)
      .def_ro("debt_delta", &credit::MertonGreeks::debt_delta)
      .def_ro("spread_elasticity_asset_bps", &credit::MertonGreeks::spread_elasticity_asset_bps)
      .def_ro("spread_vega_bps_per_pct", &credit::MertonGreeks::spread_vega_bps_per_pct)
      .def_ro("hedge_ratio_per_1m_debt", &credit::MertonGreeks::hedge_ratio_per_1m_debt)
      .def("__repr__", [](const credit::MertonGreeks& g) {
        return "<MertonGreeks equity_delta=" + std::to_string(g.equity_delta) +
               " debt_delta=" + std::to_string(g.debt_delta) + ">";
      });

  nb::class_<credit::MertonResult>(m, "MertonResult")
      .def_ro("v0", &credit::MertonResult::v0)
      .def_ro("sigma_v", &credit::MertonResult::sigma_v)
      .def_ro("d1", &credit::MertonResult::d1)
      .def_ro("d2", &credit::MertonResult::d2)
      .def_ro("dd_risk_neutral", &credit::MertonResult::dd_risk_neutral)
      .def_ro("dd_physical", &credit::MertonResult::dd_physical)
      .def_ro("pd_risk_neutral", &credit::MertonResult::pd_risk_neutral)
      .def_ro("pd_physical", &credit::MertonResult::pd_physical)
      .def_ro("asset_drift", &credit::MertonResult::asset_drift)
      .def_ro("implied_debt_value", &credit::MertonResult::implied_debt_value)
      .def_ro("risk_free_debt_pv", &credit::MertonResult::risk_free_debt_pv)
      .def_ro("implied_spread_decimal", &credit::MertonResult::implied_spread_decimal)
      .def_ro("implied_spread_bps", &credit::MertonResult::implied_spread_bps)
      .def_ro("leverage_ratio", &credit::MertonResult::leverage_ratio)
      .def_ro("equity_to_asset_vol_ratio", &credit::MertonResult::equity_to_asset_vol_ratio)
      .def_ro("put_call_parity_error", &credit::MertonResult::put_call_parity_error)
      .def_ro("solver_converged", &credit::MertonResult::solver_converged)
      .def_ro("iterations", &credit::MertonResult::iterations)
      .def_ro("residual_norm", &credit::MertonResult::residual_norm)
      .def_ro("greeks", &credit::MertonResult::greeks)
      .def_ro("black_cox", &credit::MertonResult::black_cox)
      .def("__repr__", [](const credit::MertonResult& r) {
        return "<MertonResult v0=" + std::to_string(r.v0) +
               " sigma_v=" + std::to_string(r.sigma_v) +
               " dd_rn=" + std::to_string(r.dd_risk_neutral) +
               " converged=" + (r.solver_converged ? "True" : "False") + ">";
      });

  nb::class_<PyRmtDenoiseResult>(m, "RmtDenoiseResult")
      .def_prop_ro("denoised_corr",
                   [](const PyRmtDenoiseResult& r) { return eigen_mat_to_numpy(r.denoised_corr); },
                   nb::rv_policy::automatic)
      .def_prop_ro("raw_eigenvalues",
                   [](const PyRmtDenoiseResult& r) { return eigen_vec_to_numpy(r.raw_eigenvalues); },
                   nb::rv_policy::automatic)
      .def_prop_ro("denoised_eigenvalues",
                   [](const PyRmtDenoiseResult& r) {
                     return eigen_vec_to_numpy(r.denoised_eigenvalues);
                   },
                   nb::rv_policy::automatic)
      .def_ro("q_ratio", &PyRmtDenoiseResult::q_ratio)
      .def_ro("lambda_plus", &PyRmtDenoiseResult::lambda_plus)
      .def_ro("lambda_minus", &PyRmtDenoiseResult::lambda_minus)
      .def_ro("bulk_variance", &PyRmtDenoiseResult::bulk_variance)
      .def_ro("num_signal_modes", &PyRmtDenoiseResult::num_signal_modes)
      .def_ro("num_noise_modes", &PyRmtDenoiseResult::num_noise_modes)
      .def_ro("variance_explained_by_signal", &PyRmtDenoiseResult::variance_explained_by_signal)
      .def_ro("condition_number_raw", &PyRmtDenoiseResult::condition_number_raw)
      .def_ro("condition_number_denoised", &PyRmtDenoiseResult::condition_number_denoised)
      .def("__repr__", [](const PyRmtDenoiseResult& r) {
        return "<RmtDenoiseResult signal_modes=" + std::to_string(r.num_signal_modes) +
               " lambda_plus=" + std::to_string(r.lambda_plus) +
               " cond_raw=" + std::to_string(r.condition_number_raw) +
               " cond_denoised=" + std::to_string(r.condition_number_denoised) + ">";
      });

  nb::class_<credit::CopulaSimResult>(m, "CopulaSimResult")
      .def_ro("expected_loss", &credit::CopulaSimResult::expected_loss)
      .def_ro("var_95", &credit::CopulaSimResult::var_95)
      .def_ro("var_99", &credit::CopulaSimResult::var_99)
      .def_ro("es_95", &credit::CopulaSimResult::es_95)
      .def_ro("es_99", &credit::CopulaSimResult::es_99)
      .def_ro("es_99_stderr", &credit::CopulaSimResult::es_99_stderr)
      .def_ro("max_loss", &credit::CopulaSimResult::max_loss)
      .def_ro("standalone_es_99", &credit::CopulaSimResult::standalone_es_99)
      .def_ro("diversification_benefit_99", &credit::CopulaSimResult::diversification_benefit_99)
      .def_ro("ess_ratio", &credit::CopulaSimResult::ess_ratio)
      .def_prop_ro("component_es_99",
                   [](const credit::CopulaSimResult& r) {
                     return std_vec_to_numpy(r.component_es_99);
                   },
                   nb::rv_policy::automatic)
      .def("__repr__", [](const credit::CopulaSimResult& r) {
        return "<CopulaSimResult EL=" + std::to_string(r.expected_loss) +
               " VaR99=" + std::to_string(r.var_99) + " ES99=" + std::to_string(r.es_99) + ">";
      });

  m.def(
      "solve_merton",
      [](double equity_value,
         double equity_vol,
         double default_point,
         double risk_free_rate,
         double horizon_years,
         double equity_risk_premium,
         nb::object asset_drift_override,
         nb::object barrier_growth_rate,
         double recovery_rate,
         bool compute_bc) {
        credit::MertonInput inp;
        inp.equity_value = equity_value;
        inp.equity_vol = equity_vol;
        inp.default_point = default_point;
        inp.risk_free_rate = risk_free_rate;
        inp.horizon_years = horizon_years;
        inp.equity_risk_premium = equity_risk_premium;
        if (!asset_drift_override.is_none()) {
          inp.asset_drift_override = nb::cast<double>(asset_drift_override);
        }
        if (!barrier_growth_rate.is_none()) {
          inp.barrier_growth_rate = nb::cast<double>(barrier_growth_rate);
        }
        inp.recovery_rate = recovery_rate;
        return credit::solve_merton(inp, compute_bc);
      },
      nb::arg("equity_value"), nb::arg("equity_vol"), nb::arg("default_point"),
      nb::arg("risk_free_rate") = 0.04, nb::arg("horizon_years") = 1.0,
      nb::arg("equity_risk_premium") = 0.05, nb::arg("asset_drift_override") = nb::none(),
      nb::arg("barrier_growth_rate") = nb::none(), nb::arg("recovery_rate") = 0.40,
      nb::arg("compute_bc") = true);

  m.def(
      "compute_black_cox",
      [](double v0,
         double sigma_v,
         double default_point,
         double risk_free_rate,
         double asset_drift,
         double horizon_years,
         nb::object barrier_growth_rate,
         double recovery_rate,
         nb::object merton_pd_rn) {
        const double gamma = barrier_growth_rate.is_none()
                                 ? std::numeric_limits<double>::quiet_NaN()
                                 : nb::cast<double>(barrier_growth_rate);
        const double m_pd = merton_pd_rn.is_none()
                                ? std::numeric_limits<double>::quiet_NaN()
                                : nb::cast<double>(merton_pd_rn);
        return credit::compute_black_cox(v0, sigma_v, default_point, risk_free_rate, asset_drift,
                                         horizon_years, gamma, recovery_rate, m_pd);
      },
      nb::arg("v0"), nb::arg("sigma_v"), nb::arg("default_point"),
      nb::arg("risk_free_rate"), nb::arg("asset_drift"), nb::arg("horizon_years") = 1.0,
      nb::arg("barrier_growth_rate") = nb::none(), nb::arg("recovery_rate") = 0.40,
      nb::arg("merton_pd_rn") = nb::none());

  m.def(
      "solve_panel_batch",
      [](ContigVec equity_value,
         ContigVec equity_vol,
         ContigVec default_point,
         ContigVec risk_free_rate,
         ContigVec horizon_years,
         bool compute_black_cox,
         double recovery_rate,
         int num_threads) {
        const std::size_t n = equity_value.shape(0);
        if (equity_vol.shape(0) != n || default_point.shape(0) != n ||
            risk_free_rate.shape(0) != n || horizon_years.shape(0) != n) {
          throw std::invalid_argument("All panel batch input arrays must have the same length");
        }

        double* out_v0 = new double[n];
        double* out_sv = new double[n];
        double* out_d1 = new double[n];
        double* out_d2 = new double[n];
        double* out_dd = new double[n];
        double* out_pd = new double[n];
        double* out_spread = new double[n];
        double* out_edelta = new double[n];
        double* out_bdelta = new double[n];
        double* out_res = new double[n];
        std::uint8_t* out_conv = new std::uint8_t[n];
        double* out_bc_pd = compute_black_cox ? new double[n] : nullptr;
        double* out_bc_spread = compute_black_cox ? new double[n] : nullptr;

        credit::PanelBatchOutput out_view{
            .v0 = out_v0,
            .sigma_v = out_sv,
            .d1 = out_d1,
            .d2 = out_d2,
            .dd_risk_neutral = out_dd,
            .pd_risk_neutral = out_pd,
            .implied_spread_bps = out_spread,
            .black_cox_pd_rn = out_bc_pd,
            .black_cox_spread_bps = out_bc_spread,
            .equity_delta = out_edelta,
            .debt_delta = out_bdelta,
            .residual_norm = out_res,
            .converged = out_conv,
        };

        const double* e0_ptr = equity_value.data();
        const double* se_ptr = equity_vol.data();
        const double* d_ptr = default_point.data();
        const double* r_ptr = risk_free_rate.data();
        const double* t_ptr = horizon_years.data();

        {
          nb::gil_scoped_release release;
          credit::solve_panel_batch(e0_ptr, se_ptr, d_ptr, r_ptr, t_ptr, n, out_view,
                                    compute_black_cox, recovery_rate, num_threads);
        }

        nb::dict result;
        result["v0"] = wrap_owned_1d<double>(out_v0, n);
        result["sigma_v"] = wrap_owned_1d<double>(out_sv, n);
        result["d1"] = wrap_owned_1d<double>(out_d1, n);
        result["d2"] = wrap_owned_1d<double>(out_d2, n);
        result["dd_risk_neutral"] = wrap_owned_1d<double>(out_dd, n);
        result["pd_risk_neutral"] = wrap_owned_1d<double>(out_pd, n);
        result["implied_spread_bps"] = wrap_owned_1d<double>(out_spread, n);
        result["equity_delta"] = wrap_owned_1d<double>(out_edelta, n);
        result["debt_delta"] = wrap_owned_1d<double>(out_bdelta, n);
        result["residual_norm"] = wrap_owned_1d<double>(out_res, n);
        result["converged"] = wrap_owned_1d<bool>(reinterpret_cast<bool*>(out_conv), n);
        if (compute_black_cox) {
          result["black_cox_pd_rn"] = wrap_owned_1d<double>(out_bc_pd, n);
          result["black_cox_spread_bps"] = wrap_owned_1d<double>(out_bc_spread, n);
        }
        return result;
      },
      nb::arg("equity_value"), nb::arg("equity_vol"), nb::arg("default_point"),
      nb::arg("risk_free_rate"), nb::arg("horizon_years"),
      nb::arg("compute_black_cox") = true, nb::arg("recovery_rate") = 0.40,
      nb::arg("num_threads") = 0);

  m.def(
      "denoise_correlation_rmt",
      [](ContigMat corr_matrix,
         int num_observations,
         bool bulk_adjusted,
         double shrinkage_alpha,
         double psd_floor) {
        if (corr_matrix.shape(0) != corr_matrix.shape(1)) {
          throw std::invalid_argument("corr_matrix must be square");
        }
        Eigen::MatrixXd corr = numpy_to_eigen_mat(corr_matrix);
        credit::RmtDenoiseConfig cfg;
        cfg.mode = bulk_adjusted ? credit::MPNoiseMode::BulkAdjusted
                                 : credit::MPNoiseMode::Standard;
        cfg.shrinkage_alpha = shrinkage_alpha;
        cfg.psd_floor = psd_floor;

        credit::RmtDenoiseResult res;
        {
          nb::gil_scoped_release release;
          res = credit::denoise_correlation_rmt(corr, num_observations, cfg);
        }
        return PyRmtDenoiseResult{
            .denoised_corr = std::move(res.denoised_corr),
            .raw_eigenvalues = std::move(res.raw_eigenvalues),
            .denoised_eigenvalues = std::move(res.denoised_eigenvalues),
            .q_ratio = res.q_ratio,
            .lambda_plus = res.lambda_plus,
            .lambda_minus = res.lambda_minus,
            .bulk_variance = res.bulk_variance,
            .num_signal_modes = res.num_signal_modes,
            .num_noise_modes = res.num_noise_modes,
            .variance_explained_by_signal = res.variance_explained_by_signal,
            .condition_number_raw = res.condition_number_raw,
            .condition_number_denoised = res.condition_number_denoised,
        };
      },
      nb::arg("corr_matrix"), nb::arg("num_observations"),
      nb::arg("bulk_adjusted") = false, nb::arg("shrinkage_alpha") = 0.0,
      nb::arg("psd_floor") = 1e-6);

  m.def(
      "simulate_copula_var",
      [](ContigVec notionals,
         ContigVec recoveries,
         ContigVec pds,
         ContigMat corr_matrix,
         const std::string& copula,
         const std::string& sampling,
         int num_trials,
         double t_df,
         std::uint64_t seed,
         double is_shift,
         double is_chi2_eta,
         int num_threads) {
        const std::size_t m_pos = notionals.shape(0);
        if (recoveries.shape(0) != m_pos || pds.shape(0) != m_pos ||
            corr_matrix.shape(0) != m_pos || corr_matrix.shape(1) != m_pos) {
          throw std::invalid_argument("Input vector/matrix dimensions do not match");
        }

        std::vector<double> not_vec(notionals.data(), notionals.data() + m_pos);
        std::vector<double> rec_vec(recoveries.data(), recoveries.data() + m_pos);
        std::vector<double> pd_vec(pds.data(), pds.data() + m_pos);
        Eigen::MatrixXd corr = numpy_to_eigen_mat(corr_matrix);

        credit::CopulaConfig cfg;
        const std::string c_low = to_lower(copula);
        if (c_low == "gaussian") {
          cfg.copula = credit::CopulaType::Gaussian;
        } else if (c_low == "student_t" || c_low == "student-t" || c_low == "t") {
          cfg.copula = credit::CopulaType::StudentT;
        } else {
          throw std::invalid_argument("Unknown copula type: " + copula);
        }

        const std::string s_low = to_lower(sampling);
        if (s_low == "prng" || s_low == "antithetic" || s_low == "pseudo_random_antithetic") {
          cfg.sampling = credit::SamplingScheme::PseudoRandomAntithetic;
        } else if (s_low == "sobol" || s_low == "qmc" || s_low == "sobol_qmc") {
          cfg.sampling = credit::SamplingScheme::SobolQMC;
        } else if (s_low == "is" || s_low == "importance_sampling") {
          cfg.sampling = credit::SamplingScheme::ImportanceSampling;
        } else {
          throw std::invalid_argument("Unknown sampling scheme: " + sampling);
        }

        cfg.num_trials = num_trials;
        cfg.t_df = t_df;
        cfg.seed = seed;
        cfg.is_shift = is_shift;
        cfg.is_chi2_eta = is_chi2_eta;
        cfg.num_threads = num_threads;

        credit::CopulaSimResult res;
        {
          nb::gil_scoped_release release;
          res = credit::simulate_copula_var(not_vec, rec_vec, pd_vec, corr, cfg);
        }
        return res;
      },
      nb::arg("notionals"), nb::arg("recoveries"), nb::arg("pds"), nb::arg("corr_matrix"),
      nb::arg("copula") = "student_t", nb::arg("sampling") = "importance_sampling",
      nb::arg("num_trials") = 20000, nb::arg("t_df") = 4.0, nb::arg("seed") = 42,
      nb::arg("is_shift") = 0.0, nb::arg("is_chi2_eta") = -1.0, nb::arg("num_threads") = 0);

  m.def("has_openmp", &credit::has_openmp);
  m.def("max_threads", &credit::max_threads);
}
