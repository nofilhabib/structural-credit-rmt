#pragma once

#include <Eigen/Dense>

namespace credit {

enum class MPNoiseMode {
  Standard = 0,      // sigma^2 = 1.0 (pure null correlation bulk)
  BulkAdjusted = 1,  // Laloux / Bouchaud-Potters residual variance excluding signal spikes
};

struct RmtDenoiseConfig {
  MPNoiseMode mode{MPNoiseMode::Standard};
  double shrinkage_alpha{0.0};  // 0 = pure Constant Residual Eigenvalue; in [0, 1]
  double psd_floor{1e-6};
};

struct RmtDenoiseResult {
  Eigen::MatrixXd denoised_corr;
  Eigen::VectorXd raw_eigenvalues;       // sorted descending
  Eigen::VectorXd denoised_eigenvalues;  // sorted descending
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

/// Denoise an empirical N x N correlation matrix using Random Matrix Theory
/// (Marchenko-Pastur eigenvalue clipping + Constant Residual Eigenvalue replacement)
/// for T return observations (q = N / T).
RmtDenoiseResult denoise_correlation_rmt(const Eigen::MatrixXd& corr,
                                         int num_observations,
                                         const RmtDenoiseConfig& cfg = {});

}  // namespace credit
