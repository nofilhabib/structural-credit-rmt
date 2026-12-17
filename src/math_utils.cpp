#include "credit/math_utils.hpp"

#include <algorithm>
#include <limits>

namespace credit::math {

double log_norm_sf(double x) noexcept {
  if (x <= 25.0) {
    return std::log(norm_sf(x));
  }
  const double inv_x2 = 1.0 / (x * x);
  // Asymptotic expansion of Mills ratio factor:
  // 1 - x^{-2} + 3 x^{-4} - 15 x^{-6} + 105 x^{-8} - 945 x^{-10}
  const double corr =
      1.0 + inv_x2 * (-1.0 + inv_x2 * (3.0 + inv_x2 * (-15.0 + inv_x2 * (105.0 - 945.0 * inv_x2))));
  return -0.5 * x * x - std::log(x) - kHalfLn2Pi + std::log(std::max(corr, 1e-300));
}

double norm_inv_cdf(double p) noexcept {
  if (p <= 0.0) {
    return -std::numeric_limits<double>::infinity();
  }
  if (p >= 1.0) {
    return std::numeric_limits<double>::infinity();
  }
  if (p == 0.5) {
    return 0.0;
  }

  // Compute magnitude using lower tail q = min(p, 1 - p) to avoid loss of significance.
  const bool upper = (p > 0.5);
  const double q = upper ? (1.0 - p) : p;

  // Acklam's rational approximation for lower/central region, then asymptotic init for ultra-rare q.
  double x = 0.0;
  constexpr double p_low = 0.02425;
  if (q < p_low) {
    if (q < 1e-300) {
      const double log_q = std::log(q);
      x = -std::sqrt(-2.0 * (log_q + kHalfLn2Pi));
    } else {
      constexpr double c1 = -7.784894002430293e-03;
      constexpr double c2 = -3.223964580411365e-01;
      constexpr double c3 = -2.400758277161838e+00;
      constexpr double c4 = -2.549732539343734e+00;
      constexpr double c5 = 4.374664141464968e+00;
      constexpr double c6 = 2.938163982698783e+00;
      constexpr double d1 = 7.784695709041462e-03;
      constexpr double d2 = 3.224671290700398e-01;
      constexpr double d3 = 2.445134137142996e+00;
      constexpr double d4 = 3.754408661907416e+00;
      const double r = std::sqrt(-2.0 * std::log(q));
      x = (((((c1 * r + c2) * r + c3) * r + c4) * r + c5) * r + c6) /
          ((((d1 * r + d2) * r + d3) * r + d4) * r + 1.0);
    }
  } else {
    constexpr double a1 = -3.969683028665376e+01;
    constexpr double a2 = 2.209460984245205e+02;
    constexpr double a3 = -2.759285104469687e+02;
    constexpr double a4 = 1.383577518672690e+02;
    constexpr double a5 = -3.066479806614716e+01;
    constexpr double a6 = 2.506628277459239e+00;
    constexpr double b1 = -5.447609879822406e+01;
    constexpr double b2 = 1.615858368580409e+02;
    constexpr double b3 = -1.556989798598866e+02;
    constexpr double b4 = 6.680131188771972e+01;
    constexpr double b5 = -1.328068155288572e+01;
    const double u = q - 0.5;
    const double r = u * u;
    x = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * u /
        (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
  }

  // Two Halley steps using norm_sf(-x) (since x <= 0) for full double precision.
  for (int iter = 0; iter < 2; ++iter) {
    const double err = norm_sf(-x) - q;
    const double pdf = norm_pdf(x);
    if (pdf <= 0.0) {
      break;
    }
    const double u = err / pdf;
    x -= u / (1.0 + 0.5 * x * u);
  }
  return upper ? -x : x;
}

namespace {

double betacf(double a, double b, double x) noexcept {
  constexpr int kMaxIter = 200;
  constexpr double kEps = std::numeric_limits<double>::epsilon();
  constexpr double kFpMin = std::numeric_limits<double>::min() / kEps;

  const double qab = a + b;
  const double qap = a + 1.0;
  const double qam = a - 1.0;
  double c = 1.0;
  double d = 1.0 - qab * x / qap;
  if (std::abs(d) < kFpMin) {
    d = kFpMin;
  }
  d = 1.0 / d;
  double h = d;

  for (int m = 1; m <= kMaxIter; ++m) {
    const double m2 = 2.0 * static_cast<double>(m);
    double aa = static_cast<double>(m) * (b - static_cast<double>(m)) * x /
                ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (std::abs(d) < kFpMin) {
      d = kFpMin;
    }
    c = 1.0 + aa / c;
    if (std::abs(c) < kFpMin) {
      c = kFpMin;
    }
    d = 1.0 / d;
    h *= d * c;

    aa = -(a + static_cast<double>(m)) * (qab + static_cast<double>(m)) * x /
         ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (std::abs(d) < kFpMin) {
      d = kFpMin;
    }
    c = 1.0 + aa / c;
    if (std::abs(c) < kFpMin) {
      c = kFpMin;
    }
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::abs(del - 1.0) <= kEps) {
      break;
    }
  }
  return h;
}

double gamma_p_series(double a, double x) noexcept {
  constexpr int kMaxIter = 500;
  constexpr double kEps = std::numeric_limits<double>::epsilon();
  const double gln = std::lgamma(a);
  double ap = a;
  double sum = 1.0 / a;
  double del = sum;
  for (int n = 1; n <= kMaxIter; ++n) {
    ap += 1.0;
    del *= x / ap;
    sum += del;
    if (std::abs(del) <= std::abs(sum) * kEps) {
      break;
    }
  }
  return sum * std::exp(-x + a * std::log(x) - gln);
}

double gamma_q_cf(double a, double x) noexcept {
  constexpr int kMaxIter = 500;
  constexpr double kEps = std::numeric_limits<double>::epsilon();
  constexpr double kFpMin = std::numeric_limits<double>::min() / kEps;
  const double gln = std::lgamma(a);

  double b = x + 1.0 - a;
  double c = 1.0 / kFpMin;
  double d = 1.0 / b;
  double h = d;
  for (int i = 1; i <= kMaxIter; ++i) {
    const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
    b += 2.0;
    d = an * d + b;
    if (std::abs(d) < kFpMin) {
      d = kFpMin;
    }
    c = b + an / c;
    if (std::abs(c) < kFpMin) {
      c = kFpMin;
    }
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::abs(del - 1.0) <= kEps) {
      break;
    }
  }
  return std::exp(-x + a * std::log(x) - gln) * h;
}

}  // namespace

double regularized_incomplete_beta(double a, double b, double x) noexcept {
  if (x <= 0.0) {
    return 0.0;
  }
  if (x >= 1.0) {
    return 1.0;
  }
  const double log_bt = std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                        a * std::log(x) + b * std::log(1.0 - x);
  const double bt = std::exp(log_bt);
  if (x < (a + 1.0) / (a + b + 2.0)) {
    return bt * betacf(a, b, x) / a;
  }
  return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

double regularized_gamma_p(double a, double x) noexcept {
  if (x <= 0.0) {
    return 0.0;
  }
  if (x < a + 1.0) {
    return std::min(1.0, std::max(0.0, gamma_p_series(a, x)));
  }
  return std::min(1.0, std::max(0.0, 1.0 - gamma_q_cf(a, x)));
}

double chi2_inv_cdf(double p, double df) noexcept {
  if (p <= 0.0) {
    return 0.0;
  }
  if (p >= 1.0) {
    return std::numeric_limits<double>::infinity();
  }
  const double a = 0.5 * df;

  // Wilson-Hilferty approximation as initial guess for y = x / 2.
  const double z = norm_inv_cdf(p);
  const double c = 2.0 / (9.0 * df);
  const double wh = 1.0 - c + z * std::sqrt(c);
  double x = (wh > 0.0) ? (df * wh * wh * wh) : std::max(1e-6, df * p);
  double y = std::max(1e-12, 0.5 * x);

  const double gln = std::lgamma(a);
  for (int iter = 0; iter < 16; ++iter) {
    const double cdf = regularized_gamma_p(a, y);
    const double err = cdf - p;
    if (std::abs(err) <= 1e-14 * std::max(1e-12, p)) {
      break;
    }
    const double log_pdf = (a - 1.0) * std::log(y) - y - gln;
    const double pdf = std::exp(log_pdf);
    if (!(pdf > 0.0) || !std::isfinite(pdf)) {
      break;
    }
    const double step = err / pdf;
    double y_new = y - step;
    if (y_new <= 0.0) {
      y_new = 0.5 * y;
    }
    if (std::abs(y_new - y) <= 1e-14 * std::max(1.0, y)) {
      y = y_new;
      break;
    }
    y = y_new;
  }
  return 2.0 * y;
}

double student_t_sf(double t, double df) noexcept {
  if (t == 0.0) {
    return 0.5;
  }
  const double abs_t = std::abs(t);
  const double x = df / (df + abs_t * abs_t);
  const double half_ib = 0.5 * regularized_incomplete_beta(0.5 * df, 0.5, x);
  return (t >= 0.0) ? half_ib : (1.0 - half_ib);
}

double student_t_cdf(double t, double df) noexcept {
  if (t == 0.0) {
    return 0.5;
  }
  const double abs_t = std::abs(t);
  const double x = df / (df + abs_t * abs_t);
  const double half_ib = 0.5 * regularized_incomplete_beta(0.5 * df, 0.5, x);
  return (t < 0.0) ? half_ib : (1.0 - half_ib);
}

double student_t_inv_cdf(double p, double df) noexcept {
  if (p <= 0.0) {
    return -std::numeric_limits<double>::infinity();
  }
  if (p >= 1.0) {
    return std::numeric_limits<double>::infinity();
  }
  if (p == 0.5) {
    return 0.0;
  }

  // Fast exact closed forms for common df=1 (Cauchy) and df=2
  if (df == 1.0) {
    return std::tan(kPi * (p - 0.5));
  }
  if (df == 2.0) {
    const double u = p - 0.5;
    return 2.0 * u / std::sqrt(0.5 - 2.0 * u * u);
  }

  const bool upper = (p > 0.5);
  const double q = upper ? (1.0 - p) : p;  // q in (0, 0.5)

  // Initial guess: Cornish-Fisher for central quantiles, power-law tail inverse for ultra-rare q.
  const double z = -norm_inv_cdf(q);  // z > 0
  double x = 0.0;
  if (q < 1e-4) {
    // Upper tail decays as c * x^{-df}: exact leading coefficient gives accurate bracket start
    const double log_c = std::lgamma(0.5 * (df + 1.0)) - std::lgamma(0.5 * df) -
                         0.5 * std::log(kPi * df) + 0.5 * df * std::log(df) - std::log(df);
    x = std::exp((log_c - std::log(q)) / df);
    x = std::max(x, z);
  } else {
    const double z3 = z * z * z;
    const double z5 = z3 * z * z;
    const double g1 = (z3 + z) / 4.0;
    const double g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z) / 96.0;
    x = z + g1 / df + g2 / (df * df);
  }

  // Solve g(u) = log(student_t_sf(exp(u), df)) - log(q) = 0 in log-space u = log(x)
  const double log_q = std::log(q);
  const double log_norm_const =
      std::lgamma(0.5 * (df + 1.0)) - std::lgamma(0.5 * df) - 0.5 * std::log(kPi * df);
  double u = std::log(std::max(x, 1e-12));

  for (int iter = 0; iter < 30; ++iter) {
    const double val_x = std::exp(u);
    const double sf = student_t_sf(val_x, df);
    if (!(sf > 0.0)) {
      u -= 0.5;
      continue;
    }
    const double err = std::log(sf) - log_q;
    if (std::abs(err) <= 1e-14) {
      x = val_x;
      break;
    }
    const double log_pdf = log_norm_const - 0.5 * (df + 1.0) * std::log1p((val_x * val_x) / df);
    // d/du log(sf(e^u)) = -pdf(x) * x / sf(x)
    const double slope = -std::exp(log_pdf + u - std::log(sf));
    if (!std::isfinite(slope) || std::abs(slope) < 1e-30) {
      break;
    }
    const double du = std::clamp(-err / slope, -2.0, 2.0);
    u += du;
    x = std::exp(u);
    if (std::abs(du) <= 1e-14) {
      break;
    }
  }
  return upper ? x : -x;
}

}  // namespace credit::math
