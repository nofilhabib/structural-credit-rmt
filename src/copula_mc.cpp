#include "credit/copula_mc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>

#if CREDIT_HAS_OPENMP
#include <omp.h>
#endif

#include "credit/math_utils.hpp"

namespace credit {

namespace {

// ---------------------------------------------------------------------------
// Deterministic Xoshiro256** + SplitMix64 (thread-count invariant per trial)
// ---------------------------------------------------------------------------
inline std::uint64_t splitmix64(std::uint64_t& state) noexcept {
  std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline std::uint64_t rotl(std::uint64_t x, int k) noexcept {
  return (x << k) | (x >> (64 - k));
}

struct Xoshiro256ss {
  std::array<std::uint64_t, 4> s{};

  explicit Xoshiro256ss(std::uint64_t seed_val) noexcept {
    std::uint64_t sm = seed_val;
    s[0] = splitmix64(sm);
    s[1] = splitmix64(sm);
    s[2] = splitmix64(sm);
    s[3] = splitmix64(sm);
  }

  inline std::uint64_t next_u64() noexcept {
    const std::uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
    const std::uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return result;
  }

  // Uniform in (0, 1) excluding exact 0 and 1.
  inline double next_uniform() noexcept {
    constexpr double kScale = 1.0 / static_cast<double>(1ULL << 53);
    const std::uint64_t r = next_u64() >> 11;
    return (static_cast<double>(r) + 0.5) * kScale;
  }

  inline double next_normal() noexcept {
    const double u1 = next_uniform();
    const double u2 = next_uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * math::kPi * u2);
  }

  inline void next_normal_pair(double& z1, double& z2) noexcept {
    const double u1 = next_uniform();
    const double u2 = next_uniform();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double angle = 2.0 * math::kPi * u2;
    z1 = r * std::cos(angle);
    z2 = r * std::sin(angle);
  }

  // Marsaglia-Tsang standard Gamma(alpha, scale = 1.0) sampler for alpha > 0.
  inline double next_gamma(double alpha) noexcept {
    if (alpha < 1.0) {
      const double u = next_uniform();
      return next_gamma(alpha + 1.0) * std::pow(u, 1.0 / alpha);
    }
    const double d = alpha - 1.0 / 3.0;
    const double c = 1.0 / std::sqrt(9.0 * d);
    for (;;) {
      double x = 0.0;
      double v = 0.0;
      do {
        x = next_normal();
        v = 1.0 + c * x;
      } while (v <= 0.0);
      v = v * v * v;
      const double u = next_uniform();
      if (u < 1.0 - 0.0331 * (x * x) * (x * x)) {
        return d * v;
      }
      if (std::log(u) < 0.5 * x * x + d * (1.0 - v + std::log(v))) {
        return d * v;
      }
    }
  }
};

// ---------------------------------------------------------------------------
// Joe-Kuo Sobol Direction Numbers (64 dimensions, 30 bits)
// Matches scipy.stats.qmc.Sobol(d=64, scramble=False) identically.
// ---------------------------------------------------------------------------
constexpr int kSobolMaxDims = 64;
constexpr int kSobolBits = 30;

struct SobolDimSpec {
  std::uint32_t poly;
  std::array<std::uint32_t, 10> m_init;
};

constexpr std::array<SobolDimSpec, kSobolMaxDims> kSobolSpecs = {{
    {1, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
    {3, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
    {7, {1, 3, 0, 0, 0, 0, 0, 0, 0, 0}},
    {11, {1, 3, 1, 0, 0, 0, 0, 0, 0, 0}},
    {13, {1, 1, 1, 0, 0, 0, 0, 0, 0, 0}},
    {19, {1, 1, 3, 3, 0, 0, 0, 0, 0, 0}},
    {25, {1, 3, 5, 13, 0, 0, 0, 0, 0, 0}},
    {37, {1, 1, 5, 5, 17, 0, 0, 0, 0, 0}},
    {41, {1, 1, 5, 5, 5, 0, 0, 0, 0, 0}},
    {47, {1, 1, 7, 11, 19, 0, 0, 0, 0, 0}},
    {55, {1, 1, 5, 1, 1, 0, 0, 0, 0, 0}},
    {59, {1, 1, 1, 3, 11, 0, 0, 0, 0, 0}},
    {61, {1, 3, 5, 5, 31, 0, 0, 0, 0, 0}},
    {67, {1, 3, 3, 9, 7, 49, 0, 0, 0, 0}},
    {91, {1, 1, 1, 15, 21, 21, 0, 0, 0, 0}},
    {97, {1, 3, 1, 13, 27, 49, 0, 0, 0, 0}},
    {103, {1, 1, 1, 15, 7, 5, 0, 0, 0, 0}},
    {109, {1, 3, 1, 15, 13, 25, 0, 0, 0, 0}},
    {115, {1, 1, 5, 5, 19, 61, 0, 0, 0, 0}},
    {131, {1, 3, 7, 11, 23, 15, 103, 0, 0, 0}},
    {137, {1, 3, 7, 13, 13, 15, 69, 0, 0, 0}},
    {143, {1, 1, 3, 13, 7, 35, 63, 0, 0, 0}},
    {145, {1, 3, 5, 9, 1, 25, 53, 0, 0, 0}},
    {157, {1, 3, 1, 13, 9, 35, 107, 0, 0, 0}},
    {167, {1, 3, 1, 5, 27, 61, 31, 0, 0, 0}},
    {171, {1, 1, 5, 11, 19, 41, 61, 0, 0, 0}},
    {185, {1, 3, 5, 3, 3, 13, 69, 0, 0, 0}},
    {191, {1, 1, 7, 13, 1, 19, 1, 0, 0, 0}},
    {193, {1, 3, 7, 5, 13, 19, 59, 0, 0, 0}},
    {203, {1, 1, 3, 9, 25, 29, 41, 0, 0, 0}},
    {211, {1, 3, 5, 13, 23, 1, 55, 0, 0, 0}},
    {213, {1, 3, 7, 3, 13, 59, 17, 0, 0, 0}},
    {229, {1, 3, 1, 3, 5, 53, 69, 0, 0, 0}},
    {239, {1, 1, 5, 5, 23, 33, 13, 0, 0, 0}},
    {241, {1, 1, 7, 7, 1, 61, 123, 0, 0, 0}},
    {247, {1, 1, 7, 9, 13, 61, 49, 0, 0, 0}},
    {253, {1, 3, 3, 5, 3, 55, 33, 0, 0, 0}},
    {285, {1, 3, 1, 15, 31, 13, 49, 245, 0, 0}},
    {299, {1, 3, 5, 15, 31, 59, 63, 97, 0, 0}},
    {301, {1, 3, 1, 11, 11, 11, 77, 249, 0, 0}},
    {333, {1, 3, 1, 11, 27, 43, 71, 9, 0, 0}},
    {351, {1, 1, 7, 15, 21, 11, 81, 45, 0, 0}},
    {355, {1, 3, 7, 3, 25, 31, 65, 79, 0, 0}},
    {357, {1, 3, 1, 1, 19, 11, 3, 205, 0, 0}},
    {361, {1, 1, 5, 9, 19, 21, 29, 157, 0, 0}},
    {369, {1, 3, 7, 11, 1, 33, 89, 185, 0, 0}},
    {391, {1, 3, 3, 3, 15, 9, 79, 71, 0, 0}},
    {397, {1, 3, 7, 11, 15, 39, 119, 27, 0, 0}},
    {425, {1, 1, 3, 1, 11, 31, 97, 225, 0, 0}},
    {451, {1, 1, 1, 3, 23, 43, 57, 177, 0, 0}},
    {463, {1, 3, 7, 7, 17, 17, 37, 71, 0, 0}},
    {487, {1, 3, 1, 5, 27, 63, 123, 213, 0, 0}},
    {501, {1, 1, 3, 5, 11, 43, 53, 133, 0, 0}},
    {529, {1, 3, 5, 5, 29, 17, 47, 173, 479, 0}},
    {539, {1, 3, 3, 11, 3, 1, 109, 9, 69, 0}},
    {545, {1, 1, 1, 5, 17, 39, 23, 5, 343, 0}},
    {557, {1, 3, 1, 5, 25, 15, 31, 103, 499, 0}},
    {563, {1, 1, 1, 11, 11, 17, 63, 105, 183, 0}},
    {601, {1, 1, 5, 11, 9, 29, 97, 231, 363, 0}},
    {607, {1, 1, 5, 15, 19, 45, 41, 7, 383, 0}},
    {617, {1, 3, 7, 7, 31, 19, 83, 137, 221, 0}},
    {623, {1, 1, 1, 3, 23, 15, 111, 223, 83, 0}},
    {631, {1, 1, 5, 13, 31, 15, 55, 25, 161, 0}},
    {637, {1, 1, 3, 13, 25, 47, 39, 87, 257, 0}},
}};

struct SobolDirectionTable {
  std::array<std::array<std::uint32_t, kSobolBits>, kSobolMaxDims> v{};

  SobolDirectionTable() noexcept {
    for (int k = 0; k < kSobolBits; ++k) {
      v[0][k] = 1U << (kSobolBits - 1 - k);
    }
    for (int dim = 1; dim < kSobolMaxDims; ++dim) {
      const std::uint32_t P = kSobolSpecs[dim].poly;
      int s = 0;
      std::uint32_t tmp = P >> 1;
      while (tmp > 0U) {
        ++s;
        tmp >>= 1;
      }
      const std::uint32_t a = (s > 1) ? ((P >> 1) & ((1U << (s - 1)) - 1U)) : 0U;
      for (int j = 0; j < s; ++j) {
        v[dim][j] = kSobolSpecs[dim].m_init[j] << (kSobolBits - 1 - j);
      }
      for (int j = s; j < kSobolBits; ++j) {
        std::uint32_t newv = v[dim][j - s] ^ (v[dim][j - s] >> s);
        for (int k = 1; k < s; ++k) {
          if ((a >> (s - 1 - k)) & 1U) {
            newv ^= v[dim][j - k];
          }
        }
        v[dim][j] = newv;
      }
    }
  }
};

inline const SobolDirectionTable& get_sobol_table() noexcept {
  static const SobolDirectionTable table;
  return table;
}

struct TrialStats {
  double var{0.0};
  double es{0.0};
};

// Compute coherent weighted VaR and ES for tail probability alpha in (0, 1).
// Assumes indices `order` sort portfolio loss descending (largest first).
TrialStats weighted_tail_stats(const std::vector<double>& losses,
                               const std::vector<double>& norm_weights,
                               const std::vector<int>& order,
                               double alpha,
                               int* out_boundary_pos = nullptr,
                               double* out_boundary_weight = nullptr) noexcept {
  double cum_w = 0.0;
  double tail_weighted_loss = 0.0;
  double var_level = losses[order.front()];
  int boundary_pos = 0;
  double boundary_w = 0.0;

  for (std::size_t r = 0; r < order.size(); ++r) {
    const int idx = order[r];
    const double w = norm_weights[idx];
    const double l = losses[idx];
    if (cum_w + w < alpha) {
      cum_w += w;
      tail_weighted_loss += w * l;
    } else {
      const double rem = std::max(0.0, alpha - cum_w);
      tail_weighted_loss += rem * l;
      var_level = l;
      boundary_pos = static_cast<int>(r);
      boundary_w = rem;
      break;
    }
  }
  if (out_boundary_pos) {
    *out_boundary_pos = boundary_pos;
  }
  if (out_boundary_weight) {
    *out_boundary_weight = boundary_w;
  }
  return TrialStats{.var = var_level, .es = tail_weighted_loss / alpha};
}

}  // namespace

void sobol_point(std::uint64_t index, int dims, double* out) noexcept {
  constexpr double kScale = 1.0 / static_cast<double>(1ULL << kSobolBits);
  const auto& tbl = get_sobol_table();
  const int eff_dims = std::min(dims, kSobolMaxDims);
  const std::uint64_t g = index ^ (index >> 1);

  for (int d = 0; d < eff_dims; ++d) {
    std::uint32_t acc = 0;
    std::uint64_t t = g;
    int b = 0;
    while (t != 0ULL && b < kSobolBits) {
      if (t & 1ULL) {
        acc ^= tbl.v[d][b];
      }
      t >>= 1;
      ++b;
    }
    out[d] = static_cast<double>(acc) * kScale;
  }
}

Eigen::MatrixXd ensure_psd_correlation(const Eigen::MatrixXd& corr, double eps) {
  if (corr.rows() != corr.cols()) {
    throw std::invalid_argument("Correlation matrix must be square");
  }
  const Eigen::Index n = corr.rows();
  const double safe_eps = std::max(1e-10, eps);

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

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(c);
  if (es.info() != Eigen::Success) {
    throw std::runtime_error("Eigen decomposition failed in ensure_psd_correlation");
  }
  Eigen::VectorXd vals = es.eigenvalues().cwiseMax(safe_eps);
  Eigen::MatrixXd psd = es.eigenvectors() * vals.asDiagonal() * es.eigenvectors().transpose();
  psd = 0.5 * (psd + psd.transpose());

  Eigen::VectorXd diag = psd.diagonal().cwiseMax(safe_eps).cwiseSqrt().cwiseInverse();
  psd = (diag.asDiagonal() * psd * diag.asDiagonal()).eval();
  psd = 0.5 * (psd + psd.transpose());
  psd.diagonal().setOnes();

  Eigen::LLT<Eigen::MatrixXd> llt_check(psd);
  if (llt_check.info() != Eigen::Success) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es2(psd);
    Eigen::VectorXd vals2 = es2.eigenvalues().cwiseMax(safe_eps);
    psd = es2.eigenvectors() * vals2.asDiagonal() * es2.eigenvectors().transpose();
    Eigen::VectorXd diag2 = psd.diagonal().cwiseMax(safe_eps).cwiseSqrt().cwiseInverse();
    psd = (diag2.asDiagonal() * psd * diag2.asDiagonal()).eval();
    psd = 0.5 * (psd + psd.transpose());
    psd.diagonal().setOnes();
  }
  return psd;
}

CopulaSimResult simulate_copula_var(const std::vector<double>& notionals,
                                    const std::vector<double>& recoveries,
                                    const std::vector<double>& pds,
                                    const Eigen::MatrixXd& corr_matrix,
                                    const CopulaConfig& cfg) {
  const std::size_t m = notionals.size();
  if (m < 2) {
    throw std::invalid_argument("Portfolio requires at least 2 positions");
  }
  if (recoveries.size() != m || pds.size() != m) {
    throw std::invalid_argument("notionals, recoveries, and pds must have equal length");
  }
  if (corr_matrix.rows() != static_cast<Eigen::Index>(m) ||
      corr_matrix.cols() != static_cast<Eigen::Index>(m)) {
    throw std::invalid_argument("corr_matrix dimensions must match number of positions");
  }
  if (cfg.num_trials < 40) {
    throw std::invalid_argument("num_trials must be >= 40");
  }
  if (cfg.copula == CopulaType::StudentT && !(cfg.t_df > 1.0)) {
    throw std::invalid_argument("t_df must be > 1.0");
  }

  const int n_trials = cfg.num_trials;
  const int m_int = static_cast<int>(m);
  const Eigen::MatrixXd psd_corr = ensure_psd_correlation(corr_matrix);

  // Per-issuer LGD and copula default thresholds
  Eigen::VectorXd lgd(m_int);
  Eigen::VectorXd lgd_active(m_int);
  Eigen::VectorXd thresh(m_int);
  std::vector<std::uint8_t> zero_pd(m, 0);

  double total_active_lgd = 0.0;
  double weighted_pd_num = 0.0;
  double standalone_es99 = 0.0;

  for (int i = 0; i < m_int; ++i) {
    const double rec = std::clamp(recoveries[i], 0.0, 0.999);
    const double l = std::max(0.0, notionals[i]) * (1.0 - rec);
    const double pd_raw = pds[i];
    lgd(i) = l;
    if (pd_raw <= 0.0 || l <= 0.0) {
      zero_pd[i] = 1;
      lgd_active(i) = 0.0;
      thresh(i) = -1e30;
    } else {
      const double pd_safe = std::clamp(pd_raw, 1e-12, 1.0 - 1e-12);
      lgd_active(i) = l;
      total_active_lgd += l;
      weighted_pd_num += l * pd_safe;
      standalone_es99 += l * std::min(1.0, pd_safe / 0.01);
      thresh(i) = (cfg.copula == CopulaType::StudentT)
                      ? math::student_t_inv_cdf(pd_safe, cfg.t_df)
                      : math::norm_inv_cdf(pd_safe);
    }
  }

  // Factor loading matrix `A` satisfying A * A^T = psd_corr, tuned per sampling scheme.
  Eigen::MatrixXd factor_mat(m_int, m_int);
  double theta = 0.0;
  double eta = 0.0;

  if (cfg.sampling == SamplingScheme::SobolQMC) {
    // Spectral PCA ordering so lowest-discrepancy Sobol coords drive largest eigenmodes.
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(psd_corr);
    if (es.info() != Eigen::Success) {
      throw std::runtime_error("PCA eigendecomposition failed in SobolQMC");
    }
    for (int col = 0; col < m_int; ++col) {
      const int rev = m_int - 1 - col;
      const double sv = std::sqrt(std::max(1e-10, es.eigenvalues()(rev)));
      factor_mat.col(col) = es.eigenvectors().col(rev) * sv;
    }
  } else {
    Eigen::LLT<Eigen::MatrixXd> llt(psd_corr);
    if (llt.info() != Eigen::Success) {
      throw std::runtime_error("Cholesky decomposition failed in simulate_copula_var");
    }
    Eigen::MatrixXd chol = llt.matrixL();

    if (cfg.sampling == SamplingScheme::ImportanceSampling) {
      // Householder rotation H mapping e_0 -> L^T * lgd_active / ||L^T * lgd_active||
      // so column 0 of A = L * H loads directly onto the portfolio LGD direction.
      Eigen::VectorXd dir_weights = (total_active_lgd > 0.0) ? lgd_active : Eigen::VectorXd::Ones(m_int);
      Eigen::VectorXd g = chol.transpose() * dir_weights;
      const double g_norm = g.norm();
      if (g_norm > 1e-15) {
        Eigen::VectorXd u_hat = g / g_norm;
        Eigen::VectorXd e0 = Eigen::VectorXd::Zero(m_int);
        e0(0) = 1.0;
        Eigen::MatrixXd h = Eigen::MatrixXd::Identity(m_int, m_int);
        if (u_hat(0) < 0.0) {
          Eigen::VectorXd v = u_hat - e0;
          const double vv = v.squaredNorm();
          if (vv > 1e-24) {
            h.noalias() -= (2.0 / vv) * (v * v.transpose());
          }
        } else {
          Eigen::VectorXd v = u_hat + e0;
          const double vv = v.squaredNorm();
          if (vv > 1e-24) {
            h.noalias() -= (2.0 / vv) * (v * v.transpose());
          }
          h.col(0) = -h.col(0);  // keeps H^T H = I and aligns H * e0 = +u_hat
        }
        factor_mat = chol * h;
      } else {
        factor_mat = chol;
      }

      if (cfg.is_shift > 0.0) {
        theta = cfg.is_shift;
      } else {
        const double mean_pd =
            (total_active_lgd > 0.0) ? std::clamp(weighted_pd_num / total_active_lgd, 1e-5, 0.40) : 0.01;
        const double z_pd = -math::norm_inv_cdf(mean_pd);
        theta = (cfg.copula == CopulaType::StudentT)
                    ? std::clamp(0.32 * z_pd, 0.55, 1.05)
                    : std::clamp(0.42 * z_pd, 0.65, 1.35);
      }

      if (cfg.copula == CopulaType::StudentT) {
        eta = (cfg.is_chi2_eta < 0.0) ? 0.15 : std::clamp(cfg.is_chi2_eta, 0.0, 0.40);
      }
    } else {
      factor_mat = chol;
    }
  }

  // Cranley-Patterson random shift vector for SobolQMC
  std::array<double, kSobolMaxDims> cp_shift{};
  {
    Xoshiro256ss shift_rng(cfg.seed ^ 0xA5A55A5A12345678ULL);
    for (int d = 0; d < kSobolMaxDims; ++d) {
      cp_shift[d] = shift_rng.next_uniform();
    }
  }

  const bool is_t = (cfg.copula == CopulaType::StudentT);
  const double half_df = 0.5 * cfg.t_df;
  const double chi2_scale_q = is_t ? (2.0 / (1.0 + 2.0 * eta)) : 2.0;
  const double log_chi2_norm = is_t ? (-half_df * std::log1p(2.0 * eta)) : 0.0;
  const int eff_sobol_norms = std::min(m_int, is_t ? (kSobolMaxDims - 1) : kSobolMaxDims);
  const int sobol_rad_dim = std::min(m_int, kSobolMaxDims - 1);
  const int sobol_total_dims = std::min(kSobolMaxDims, m_int + (is_t ? 1 : 0));

  // Deterministic trial evaluator helper for Phase 1 (all trials) and Phase 2 (tail Euler ES)
  auto eval_trial_or_pair = [&](int slot,
                                bool is_second_of_pair,
                                double* out_loss,
                                double* out_weight,
                                double* out_issuer_losses) {
    // Scratch stack-friendly vectors sized m_int
    Eigen::VectorXd y(m_int);
    double inv_scale = 1.0;
    double weight = 1.0;

    if (cfg.sampling == SamplingScheme::PseudoRandomAntithetic) {
      const int pair_idx = slot;
      Xoshiro256ss rng(cfg.seed ^ (static_cast<std::uint64_t>(pair_idx + 1) * 0x9e3779b97f4a7c15ULL));
      for (int k = 0; k + 1 < m_int; k += 2) {
        double z1 = 0.0, z2 = 0.0;
        rng.next_normal_pair(z1, z2);
        y(k) = z1;
        y(k + 1) = z2;
      }
      if (m_int & 1) {
        y(m_int - 1) = rng.next_normal();
      }
      if (is_second_of_pair) {
        y = -y;
      }
      if (is_t) {
        const double s_draw = 2.0 * rng.next_gamma(half_df);
        inv_scale = 1.0 / std::sqrt(std::max(1e-12, s_draw / cfg.t_df));
      }
    } else if (cfg.sampling == SamplingScheme::SobolQMC) {
      const int pair_idx = slot;
      std::array<double, kSobolMaxDims> sob{};
      sobol_point(static_cast<std::uint64_t>(pair_idx + 1), sobol_total_dims, sob.data());
      for (int d = 0; d < eff_sobol_norms; ++d) {
        double u = sob[d] + cp_shift[d];
        u -= std::floor(u);
        u = std::clamp(u, 1e-12, 1.0 - 1e-12);
        const double z = math::norm_inv_cdf(u);
        y(d) = is_second_of_pair ? -z : z;
      }
      if (m_int > eff_sobol_norms) {
        Xoshiro256ss rng(cfg.seed ^ (static_cast<std::uint64_t>(pair_idx + 1) * 0xbf58476d1ce4e5b9ULL));
        for (int d = eff_sobol_norms; d < m_int; ++d) {
          const double z = rng.next_normal();
          y(d) = is_second_of_pair ? -z : z;
        }
      }
      if (is_t) {
        double ur = sob[sobol_rad_dim] + cp_shift[sobol_rad_dim];
        ur -= std::floor(ur);
        ur = std::clamp(ur, 1e-12, 1.0 - 1e-12);
        const double s_draw = math::chi2_inv_cdf(ur, cfg.t_df);
        inv_scale = 1.0 / std::sqrt(std::max(1e-12, s_draw / cfg.t_df));
      }
    } else {
      // ImportanceSampling: common-factor Gaussian shift + chi2 exponential tilt
      const int trial_idx = slot;
      Xoshiro256ss rng(cfg.seed ^ (static_cast<std::uint64_t>(trial_idx + 1) * 0x9e3779b97f4a7c15ULL));
      for (int k = 0; k + 1 < m_int; k += 2) {
        double z1 = 0.0, z2 = 0.0;
        rng.next_normal_pair(z1, z2);
        y(k) = z1;
        y(k + 1) = z2;
      }
      if (m_int & 1) {
        y(m_int - 1) = rng.next_normal();
      }
      // Shift Y_0 ~ N(-theta, 1)
      y(0) -= theta;
      double log_w = theta * y(0) + 0.5 * theta * theta;
      if (is_t) {
        const double s_draw = chi2_scale_q * rng.next_gamma(half_df);
        inv_scale = 1.0 / std::sqrt(std::max(1e-12, s_draw / cfg.t_df));
        log_w += log_chi2_norm + eta * s_draw;
      }
      weight = std::exp(std::clamp(log_w, -700.0, 50.0));
    }

    Eigen::VectorXd x = factor_mat * y;
    x *= inv_scale;

    double total_l = 0.0;
    for (int i = 0; i < m_int; ++i) {
      double il = 0.0;
      if (!zero_pd[i] && x(i) <= thresh(i)) {
        il = lgd(i);
        total_l += il;
      }
      if (out_issuer_losses) {
        out_issuer_losses[i] = il;
      }
    }
    if (out_loss) *out_loss = total_l;
    if (out_weight) *out_weight = weight;
  };

  std::vector<double> losses(static_cast<std::size_t>(n_trials), 0.0);
  std::vector<double> weights(static_cast<std::size_t>(n_trials), 1.0);

#if CREDIT_HAS_OPENMP
  const int eff_threads = (cfg.num_threads > 0) ? cfg.num_threads : omp_get_max_threads();
#else
  const int eff_threads = 1;
#endif

  if (cfg.sampling == SamplingScheme::ImportanceSampling) {
#if CREDIT_HAS_OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_threads) if (n_trials >= 256 && eff_threads > 1)
#endif
    for (int j = 0; j < n_trials; ++j) {
      eval_trial_or_pair(j, false, &losses[j], &weights[j], nullptr);
    }
  } else {
    const int n_pairs = (n_trials + 1) / 2;
#if CREDIT_HAS_OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_threads) if (n_pairs >= 128 && eff_threads > 1)
#endif
    for (int p_idx = 0; p_idx < n_pairs; ++p_idx) {
      const int idx1 = 2 * p_idx;
      eval_trial_or_pair(p_idx, false, &losses[idx1], &weights[idx1], nullptr);
      const int idx2 = idx1 + 1;
      if (idx2 < n_trials) {
        eval_trial_or_pair(p_idx, true, &losses[idx2], &weights[idx2], nullptr);
      }
    }
  }

  // Normalize weights & compute ESS ratio
  double sum_w = 0.0;
  double sum_w2 = 0.0;
  double el = 0.0;
  double max_l = 0.0;
  for (int j = 0; j < n_trials; ++j) {
    sum_w += weights[j];
    sum_w2 += weights[j] * weights[j];
    max_l = std::max(max_l, losses[j]);
  }
  const double inv_sum_w = (sum_w > 0.0) ? (1.0 / sum_w) : (1.0 / static_cast<double>(n_trials));
  std::vector<double> norm_w(static_cast<std::size_t>(n_trials));
  for (int j = 0; j < n_trials; ++j) {
    norm_w[j] = weights[j] * inv_sum_w;
    el += norm_w[j] * losses[j];
  }
  const double ess_ratio =
      (sum_w2 > 0.0) ? ((sum_w * sum_w) / (static_cast<double>(n_trials) * sum_w2)) : 1.0;

  // Sort trial indices descending by loss for exact VaR/ES
  std::vector<int> order(static_cast<std::size_t>(n_trials));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) { return losses[a] > losses[b]; });

  int bnd_pos_99 = 0;
  double bnd_w_99 = 0.0;
  const TrialStats st95 = weighted_tail_stats(losses, norm_w, order, 0.05);
  const TrialStats st99 =
      weighted_tail_stats(losses, norm_w, order, 0.01, &bnd_pos_99, &bnd_w_99);

  // Phase 2: Exact Euler Component ES99 computed solely over tail trials 0..bnd_pos_99
  std::vector<double> comp_es99(m, 0.0);
  std::vector<double> issuer_scratch(m, 0.0);
  for (int r = 0; r <= bnd_pos_99; ++r) {
    const int trial_idx = order[r];
    const double u_w = (r < bnd_pos_99) ? norm_w[trial_idx] : bnd_w_99;
    if (u_w <= 0.0) {
      continue;
    }
    if (cfg.sampling == SamplingScheme::ImportanceSampling) {
      eval_trial_or_pair(trial_idx, false, nullptr, nullptr, issuer_scratch.data());
    } else {
      eval_trial_or_pair(trial_idx / 2, (trial_idx & 1) != 0, nullptr, nullptr,
                         issuer_scratch.data());
    }
    for (std::size_t i = 0; i < m; ++i) {
      comp_es99[i] += (u_w / 0.01) * issuer_scratch[i];
    }
  }

  // Empirical batch standard error across B disjoint trial sub-batches
  // (Notice: for antithetic schemes, slice by pairs so pairs stay intact in each batch!)
  double es99_stderr = 0.0;
  constexpr int kBatches = 20;
  const int batch_unit = (cfg.sampling == SamplingScheme::ImportanceSampling) ? 1 : 2;
  const int total_units = n_trials / batch_unit;
  const int units_per_batch = total_units / kBatches;
  if (units_per_batch >= 5) {
    std::array<double, kBatches> batch_es{};
    for (int b = 0; b < kBatches; ++b) {
      const int start = b * units_per_batch * batch_unit;
      const int end = (b + 1) * units_per_batch * batch_unit;
      const int len = end - start;
      double b_sum_w = 0.0;
      for (int j = start; j < end; ++j) {
        b_sum_w += weights[j];
      }
      const double b_inv = (b_sum_w > 0.0) ? (1.0 / b_sum_w) : (1.0 / static_cast<double>(len));
      std::vector<double> b_losses(static_cast<std::size_t>(len));
      std::vector<double> b_nw(static_cast<std::size_t>(len));
      for (int j = 0; j < len; ++j) {
        b_losses[j] = losses[start + j];
        b_nw[j] = weights[start + j] * b_inv;
      }
      std::vector<int> b_order(static_cast<std::size_t>(len));
      std::iota(b_order.begin(), b_order.end(), 0);
      std::sort(b_order.begin(), b_order.end(),
                [&](int i1, int i2) { return b_losses[i1] > b_losses[i2]; });
      batch_es[b] = weighted_tail_stats(b_losses, b_nw, b_order, 0.01).es;
    }
    const double mean_b =
        std::accumulate(batch_es.begin(), batch_es.end(), 0.0) / static_cast<double>(kBatches);
    double sq_diff = 0.0;
    for (double val : batch_es) {
      sq_diff += (val - mean_b) * (val - mean_b);
    }
    const double batch_std = std::sqrt(sq_diff / static_cast<double>(kBatches - 1));
    es99_stderr = batch_std / std::sqrt(static_cast<double>(kBatches));
  }

  return CopulaSimResult{
      .expected_loss = el,
      .var_95 = st95.var,
      .var_99 = st99.var,
      .es_95 = st95.es,
      .es_99 = st99.es,
      .es_99_stderr = es99_stderr,
      .max_loss = max_l,
      .standalone_es_99 = standalone_es99,
      .diversification_benefit_99 = std::max(0.0, standalone_es99 - st99.es),
      .ess_ratio = ess_ratio,
      .component_es_99 = std::move(comp_es99),
  };
}

}  // namespace credit
