#include "credit/rmt_denoiser.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace credit {

namespace {

Eigen::MatrixXd sanitize_corr_matrix(const Eigen::MatrixXd& corr) {
  const Eigen::Index n = corr.rows();
  Eigen::MatrixXd c = corr;
  for (Eigen::Index j = 0; j < n; ++j) {
    for (Eigen::Index i = 0; i < n; ++i) {
      if (!std::isfinite(c(i, j))) {
        c(i, j) = (i == j) ? 1.0 : 0.0;
      }
    }
  }
  c = 0.5 * (c + c.transpose());
  c.diagonal().setOnes();
  return c;
}

void rescale_to_unit_correlation(Eigen::MatrixXd& mat, double psd_floor) {
  const Eigen::Index n = mat.rows();
  mat = 0.5 * (mat + mat.transpose());
  Eigen::VectorXd diag = mat.diagonal().cwiseMax(psd_floor).cwiseSqrt();
  Eigen::VectorXd inv_diag = diag.cwiseInverse();
  mat = (inv_diag.asDiagonal() * mat * inv_diag.asDiagonal()).eval();
  mat = 0.5 * (mat + mat.transpose());
  mat.diagonal().setOnes();
  (void)n;
}

}  // namespace

RmtDenoiseResult denoise_correlation_rmt(const Eigen::MatrixXd& corr,
                                         int num_observations,
                                         const RmtDenoiseConfig& cfg) {
  if (corr.rows() != corr.cols()) {
    throw std::invalid_argument("Correlation matrix must be square");
  }
  if (corr.rows() < 2) {
    throw std::invalid_argument("Correlation matrix must be at least 2x2");
  }
  if (num_observations < 2) {
    throw std::invalid_argument("num_observations must be >= 2");
  }

  const Eigen::Index n = corr.rows();
  const double psd_floor = std::max(1e-10, cfg.psd_floor);
  const double alpha = std::clamp(cfg.shrinkage_alpha, 0.0, 1.0);
  const double q = static_cast<double>(n) / static_cast<double>(num_observations);
  const double sqrt_q = std::sqrt(q);

  Eigen::MatrixXd clean_in = sanitize_corr_matrix(corr);
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(clean_in);
  if (es.info() != Eigen::Success) {
    throw std::runtime_error("Eigen decomposition failed in denoise_correlation_rmt");
  }

  // Sort eigenvalues and eigenvectors in descending order.
  Eigen::VectorXd raw_evals(n);
  Eigen::MatrixXd evecs(n, n);
  for (Eigen::Index i = 0; i < n; ++i) {
    const Eigen::Index rev = n - 1 - i;
    raw_evals(i) = es.eigenvalues()(rev);
    evecs.col(i) = es.eigenvectors().col(rev);
  }

  double bulk_var = 1.0;
  const double mp_upper_factor = (1.0 + sqrt_q) * (1.0 + sqrt_q);
  const double mp_lower_factor = (q <= 1.0) ? (1.0 - sqrt_q) * (1.0 - sqrt_q) : 0.0;
  double lambda_plus = bulk_var * mp_upper_factor;
  double lambda_minus = bulk_var * mp_lower_factor;

  if (cfg.mode == MPNoiseMode::BulkAdjusted) {
    for (int iter = 0; iter < 5; ++iter) {
      double signal_sum = 0.0;
      for (Eigen::Index i = 0; i < n; ++i) {
        if (raw_evals(i) > lambda_plus) {
          signal_sum += raw_evals(i);
        }
      }
      bulk_var = std::max(0.05, 1.0 - signal_sum / static_cast<double>(n));
      const double new_lp = bulk_var * mp_upper_factor;
      const double new_lm = bulk_var * mp_lower_factor;
      const bool converged = std::abs(new_lp - lambda_plus) <= 1e-12;
      lambda_plus = new_lp;
      lambda_minus = new_lm;
      if (converged) {
        break;
      }
    }
  }

  int n_signal = 0;
  int n_noise = 0;
  double signal_sum = 0.0;
  double noise_sum = 0.0;
  for (Eigen::Index i = 0; i < n; ++i) {
    if (raw_evals(i) > lambda_plus) {
      ++n_signal;
      signal_sum += std::max(raw_evals(i), psd_floor);
    } else {
      ++n_noise;
      noise_sum += raw_evals(i);
    }
  }

  // Fallback if all eigenvalues exceed lambda_plus (extremely low q or strong signal)
  const double mean_noise =
      (n_noise > 0) ? std::max(psd_floor, noise_sum / static_cast<double>(n_noise)) : psd_floor;

  Eigen::VectorXd target_evals(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    if (raw_evals(i) > lambda_plus) {
      target_evals(i) = std::max(raw_evals(i), psd_floor);
    } else {
      const double floored = std::max(raw_evals(i), psd_floor);
      target_evals(i) = (1.0 - alpha) * mean_noise + alpha * floored;
    }
  }

  Eigen::MatrixXd denoised = evecs * target_evals.asDiagonal() * evecs.transpose();
  rescale_to_unit_correlation(denoised, psd_floor);

  // Verify final spectrum is strictly >= psd_floor after unit-diagonal rescaling.
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_out(denoised);
  if (es_out.info() != Eigen::Success) {
    throw std::runtime_error("Post-rescaling eigen decomposition failed in denoise_correlation_rmt");
  }
  if (es_out.eigenvalues()(0) < psd_floor) {
    Eigen::VectorXd clipped = es_out.eigenvalues().cwiseMax(psd_floor);
    denoised = es_out.eigenvectors() * clipped.asDiagonal() * es_out.eigenvectors().transpose();
    rescale_to_unit_correlation(denoised, psd_floor);
    es_out.compute(denoised, Eigen::EigenvaluesOnly);
  }

  Eigen::VectorXd denoised_evals(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    denoised_evals(i) = es_out.eigenvalues()(n - 1 - i);
  }

  const double raw_max = std::max(raw_evals(0), 1e-15);
  const double raw_min = raw_evals(n - 1);
  const double cond_raw =
      (raw_min > 1e-15) ? (raw_max / raw_min) : std::numeric_limits<double>::infinity();
  const double cond_den = denoised_evals(0) / std::max(denoised_evals(n - 1), psd_floor);
  const double trace_raw = std::max(1e-12, static_cast<double>(n));

  RmtDenoiseResult result;
  result.denoised_corr = std::move(denoised);
  result.raw_eigenvalues = std::move(raw_evals);
  result.denoised_eigenvalues = std::move(denoised_evals);
  result.q_ratio = q;
  result.lambda_plus = lambda_plus;
  result.lambda_minus = lambda_minus;
  result.bulk_variance = bulk_var;
  result.num_signal_modes = n_signal;
  result.num_noise_modes = n_noise;
  result.variance_explained_by_signal = std::clamp(signal_sum / trace_raw, 0.0, 1.0);
  result.condition_number_raw = cond_raw;
  result.condition_number_denoised = cond_den;
  return result;
}

}  // namespace credit
