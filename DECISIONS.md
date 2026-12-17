# Architectural & Quantitative Decisions Log

## 1. Repository Separation (`structural-credit-rmt` vs. `morton-credit`)
- **Decision:** Kept `/Users/nofil/.t3/projects/morton-credit` (Next.js / tRPC / SQLite interactive terminal) intact and created `structural-credit-rmt` as an independent C++20 / `nanobind` quantitative library and research pipeline.
- **Rationale:** Mixing web build toolchains with a numerical HPC library blurs both projects' identity. Separation enables strict CI with AddressSanitizer/UBSan, Catch2, and Google Benchmark without Node/Next overhead.

## 2. Standard Library `std::erfc` + Asymptotic Mills Ratio vs. Hand-Rolled Chebyshev
- **Decision:** Use IEEE-754 `std::erfc` for `norm_cdf`/`norm_sf` and a 6-term asymptotic Mills-ratio expansion in `log_norm_sf` above $x = 25$.
- **Rationale:** Modern AppleClang/libc++ `std::erfc` is fast and accurate to `< 1` ULP; hand-rolling Chebyshev polynomials adds risk without SIMD register batching. Meanwhile `log_norm_sf` prevents `inf * 0 = NaN` in Black-Cox Term 2 for ultra-safe issuers ($DD > 25$).

## 3. Random Matrix Theory (Marchenko-Pastur Eigenvalue Clipping)
- **Decision:** Use `Eigen::SelfAdjointEigenSolver` to partition sample correlation spectra using $\lambda_+ = (1 + \sqrt{q})^2$ ($q = N / T$), preserve signal spikes $\lambda_i > \lambda_+$, and apply Constant Residual Eigenvalue replacement on bulk modes $\lambda_i \le \lambda_+$ before unit-diagonal rescaling.
- **Rationale:** Finite-sample Wishart noise systematically depresses small eigenvalues, distorting hedged/minimum-variance portfolios and Student-$t$ copula joint tails. Preserving the bulk mean retains total trace while capping condition numbers.

## 4. Copula Variance Reduction: PCA-Sobol QMC & Common-Factor Importance Sampling
- **Decision:** Support Antithetic PRNG (`Xoshiro256**`), PCA-ordered Joe-Kuo Sobol QMC (with Cranley-Patterson shift), and Common-Factor Householder Importance Sampling (shifting the LGD-aligned Gaussian factor $Y_0 \sim \mathcal{N}(-\theta, 1)$ plus optional $\chi^2_\nu$ scale tilting $\eta < 0.5$) with exact Radon-Nikodym likelihood weights.
- **Rationale:** Binary default indicators are discontinuous, capping pure QMC asymptotic convergence at high dimensions. Common-factor Importance Sampling focuses trials directly in the multi-default tail while maintaining exact unbiasedness and bounded second moments ($\mathbb{E}_Q[W_S^2] = (1 - 4\eta^2)^{-\nu/2} < \infty$ for $\eta < 0.5$).

## 5. Evaluation Design & Fairness Safeguards
- **Vectorized Baseline:** C++20 `solve_panel_batch` is benchmarked against **both** `scipy.optimize.root` loops and an analytical vectorized NumPy Newton-Raphson solver. On Apple Silicon arm64 (`N = 625,000`), single-threaded scalar `std::erfc` + full Armijo/LM convergence guards (`288.49 ms` Merton-only) runs slightly slower than Apple Accelerate SIMD-vectorized NumPy (`168.3 ms`), while 8-thread OpenMP C++ executes zero-copy `solve_panel_batch` in **`57.88 ms`** (`2.9x` faster than vectorized NumPy, `6,703x` faster than SciPy) and `87.48 ms` including full Black–Cox and analytical Greeks.
- **Risk Calibration:** Kupiec-POF, Christoffersen CC, and Acerbi-Szekely $Z_2$ are evaluated on weekly Mark-to-Market portfolio bond returns rather than sparse 1-year default outcomes.
- **Survivorship Bias:** Backtest outputs explicitly disclose that free retail equity feeds exclude delisted defaults; production alpha validation requires CRSP/Compustat or historical SEC EDGAR XBRL point-in-time constituent records.
