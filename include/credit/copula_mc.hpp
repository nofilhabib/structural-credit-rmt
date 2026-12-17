#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <vector>

namespace credit {

enum class CopulaType {
  Gaussian = 0,
  StudentT = 1,
};

enum class SamplingScheme {
  PseudoRandomAntithetic = 0,
  SobolQMC = 1,
  ImportanceSampling = 2,
};

struct CopulaConfig {
  CopulaType copula{CopulaType::StudentT};
  SamplingScheme sampling{SamplingScheme::ImportanceSampling};
  int num_trials{20000};
  double t_df{4.0};
  std::uint64_t seed{42};
  double is_shift{0.0};     // Common-factor shift theta (>0 overrides auto-calibration)
  double is_chi2_eta{-1.0}; // Chi-square exponential tilt eta in [0, 0.4] (<0 auto)
  int num_threads{0};
};

struct CopulaSimResult {
  double expected_loss{0.0};
  double var_95{0.0};
  double var_99{0.0};
  double es_95{0.0};
  double es_99{0.0};
  double es_99_stderr{0.0};
  double max_loss{0.0};
  double standalone_es_99{0.0};
  double diversification_benefit_99{0.0};
  double ess_ratio{1.0};
  std::vector<double> component_es_99;
};

/// Sanitize an empirical correlation matrix to strict positive-definiteness with unit diagonal.
Eigen::MatrixXd ensure_psd_correlation(const Eigen::MatrixXd& corr, double eps = 1e-6);

/// Compute a 64-dimensional Sobol sequence vector in (0, 1)^dims via Gray-code random access
/// (matching Joe-Kuo new-joe-kuo-6.21201 direction numbers). Thread-safe and stateless per index.
void sobol_point(std::uint64_t index, int dims, double* out) noexcept;

/// Simulate portfolio credit losses over horizon T using a Gaussian or Student-t copula.
/// Supports OpenMP parallelization, Antithetic PRNG, PCA-ordered Sobol QMC, and
/// Common-Factor Importance Sampling with exact Euler Component ES99 attribution.
CopulaSimResult simulate_copula_var(const std::vector<double>& notionals,
                                    const std::vector<double>& recoveries,
                                    const std::vector<double>& pds,
                                    const Eigen::MatrixXd& corr_matrix,
                                    const CopulaConfig& cfg = {});

}  // namespace credit
