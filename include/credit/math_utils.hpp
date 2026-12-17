#pragma once

#include <cmath>

namespace credit::math {

inline constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
inline constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438;
inline constexpr double kHalfLn2Pi = 0.91893853320467274178032973640562;
inline constexpr double kPi = 3.14159265358979323846264338327950;

/// Standard normal probability density function phi(x).
inline double norm_pdf(double x) noexcept {
  return kInvSqrt2Pi * std::exp(-0.5 * x * x);
}

/// Standard normal cumulative distribution function Phi(x) = P(Z <= x).
inline double norm_cdf(double x) noexcept {
  return 0.5 * std::erfc(-x * kInvSqrt2);
}

/// Standard normal survival function 1 - Phi(x) = P(Z >= x).
inline double norm_sf(double x) noexcept {
  return 0.5 * std::erfc(x * kInvSqrt2);
}

/// Logarithm of the standard normal survival function log(1 - Phi(x)).
/// Uses an asymptotic Mills-ratio expansion for x > 25 to avoid underflow/NaN.
double log_norm_sf(double x) noexcept;

/// Inverse standard normal CDF Phi^{-1}(p) refined via Halley's method to ~1e-15.
double norm_inv_cdf(double p) noexcept;

/// Regularized incomplete beta function I_x(a, b) via Lentz continued fraction.
double regularized_incomplete_beta(double a, double b, double x) noexcept;

/// Regularized lower incomplete gamma function P(a, x).
double regularized_gamma_p(double a, double x) noexcept;

/// Inverse chi-square CDF F_{df}^{-1}(p) for p in (0, 1), df > 0.
double chi2_inv_cdf(double p, double df) noexcept;

/// Student-t CDF F_{df}(t) for df > 0.
double student_t_cdf(double t, double df) noexcept;

/// Student-t survival function 1 - F_{df}(t) without cancellation in the right tail.
double student_t_sf(double t, double df) noexcept;

/// Inverse Student-t CDF F_{df}^{-1}(p) for p in (0, 1), df > 0.
double student_t_inv_cdf(double p, double df) noexcept;

}  // namespace credit::math
