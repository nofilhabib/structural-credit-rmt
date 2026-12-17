# structural-credit-rmt

A C++20 / Eigen3 / OpenMP quantitative credit risk engine with zero-copy `nanobind` Python bindings, **Random Matrix Theory (Marchenko–Pastur)** correlation denoising, **Sobol QMC & Common-Factor Importance-Sampling Student-$t$ Copula** tail-risk attribution, and a **Point-in-Time (45-day SEC lag) Walk-Forward Backtesting** pipeline.

---

## Architecture

```text
structural-credit-rmt/
├── CMakeLists.txt                   # C++20, -mcpu=native / -march=native, OpenMP, Eigen3, ASan/UBSan
├── pyproject.toml                   # scikit-build-core + nanobind build
├── include/credit/
│   ├── math_utils.hpp               # std::erfc, asymptotic Mills-ratio log_norm_sf, Student-t & chi2 inverses
│   ├── merton_solver.hpp            # Log-space 2D Newton-Raphson + Armijo/LM + OpenMP solve_panel_batch
│   ├── black_cox.hpp                # Log-space First-Passage PD (overflow-safe for DD > 40)
│   ├── rmt_denoiser.hpp             # Marchenko-Pastur eigenvalue clipping & Constant Residual Eigenvalue method
│   └── copula_mc.hpp                # Xoshiro256**, 64-dim Joe-Kuo Sobol QMC, Householder Importance Sampling
├── src/                             # C++20 core implementations
├── bindings/py_module.cpp           # Zero-copy nanobind ndarray module (_credit_core)
├── python/
│   ├── structural_credit/
│   │   ├── __init__.py
│   │   └── pipeline/
│   │       ├── pit_aligner.py       # Point-in-Time SEC 45-day lag alignment (merge_asof backward)
│   │       ├── backtest_engine.py   # Kupiec-POF, Christoffersen CC, Acerbi-Szekely Z2, NW-HAC, DSR
│   │       └── empirical_study.py   # Reproducible end-to-end RMT + Copula + PIT empirical validation
│   └── notebooks/
│       └── empirical_validation.ipynb
├── benchmarks/
│   ├── bench_solver_copula.cpp      # Google Benchmark C++ microbenchmarks
│   └── compare_vs_python.py         # C++20 OpenMP vs 1T vs Vectorized NumPy vs SciPy loop + Copula VR
├── tests/
│   ├── test_numerical_stability.cpp # Catch2 C++ numerical & RMT/IS invariants
│   └── test_python_parity.py        # SciPy/statsmodels parity, PIT zero-lookahead, Kupiec/CC tests
└── .github/workflows/ci.yml         # Release + Python pytest + Debug ASan/UBSan CI
```

---

## Quantitative Methodology

### 1. Log-Space Merton (1974) + Black–Cox (1976) Structural Core
- Reparameterizes $(V_0, \sigma_V)$ into $(u, w) = (\ln(V_0 / E_0), \ln \sigma_V)$ with leverage ratio $\delta = D / E_0$, guaranteeing strict positivity and exact scale invariance:
  $$f_1(u, w) = e^u \Phi(d_1) - \delta e^{-rT} \Phi(d_2) - 1 = 0, \qquad f_2(u, w) = e^{u+w} \Phi(d_1) - \sigma_E = 0$$
- Uses an exact analytical $2 \times 2$ Jacobian with zero-duplication state caching, Armijo line search, Levenberg–Marquardt regularization, and 4-start distressed fallbacks.
- **Black–Cox First-Passage PD** (`black_cox.cpp`): evaluates the barrier-reflection Term 2 in log-space using a 6-term asymptotic Mills-ratio expansion for $\ln \Phi(-x)$ above $x = 25$:
  $$\ln \Phi(-x) \approx -\frac{x^2}{2} - \ln x - \frac{1}{2}\ln(2\pi) + \ln\!\left(1 - x^{-2} + 3x^{-4} - 15x^{-6} + 105x^{-8} - 945x^{-10}\right)$$
  eliminating `inf * 0 = NaN` cancellation on ultra-low-risk issuers ($DD > 40$).

### 2. Random Matrix Theory (Marchenko–Pastur) Correlation Denoising
- For $N$ issuers estimated over $T$ return windows ($q = N / T$), pure Wishart eigenvalues follow the Marchenko–Pastur spectrum with upper edge $\lambda_+ = \sigma^2 (1 + \sqrt{q})^2$.
- `denoise_correlation_rmt` preserves genuine market/sector factor modes ($\lambda_i > \lambda_+$), replaces noisy bulk eigenvalues ($\lambda_i \le \lambda_+$) with their mean (Constant Residual Eigenvalue method, preserving total trace), and rescales the reconstructed matrix to a strictly positive-definite unit-diagonal correlation matrix.

### 3. Copula Tail Risk: Antithetic PRNG vs. PCA-Sobol QMC vs. Importance Sampling
- Discontinuous binary default indicators cap pure Sobol QMC convergence rates in moderate/high dimensions.
- `ImportanceSampling` builds an orthogonal Householder rotation $A = L H$ whose leading factor loads directly along $L^T \text{LGD}$, shifts $Y_0 \sim \mathcal{N}(-\theta, 1)$, and applies an exponential scale tilt $S \sim \text{Gamma}(\nu/2, \frac{2}{1 + 2\eta})$ with $\eta < 0.5$ (ensuring bounded second moments $\mathbb{E}_Q[W_S^2] = (1 - 4\eta^2)^{-\nu/2} < \infty$). Exact Radon–Nikodym likelihood weights yield unbiased Expected Loss, coherent tail $\text{VaR}_{99} / \text{ES}_{99}$, and exact Euler component risk attribution ($\sum_i \text{ComponentES}_{i,99} = \text{ES}_{99}$).

---

## Quickstart (Build, Test, Benchmark)

```bash
# 1. Configure & build Release (C++ Catch2 tests, Google Benchmark, nanobind module)
cmake -S . -B build-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python" \
  -DCREDIT_ENABLE_OPENMP=ON
cmake --build build-release
ctest --test-dir build-release --output-on-failure

# 2. Build & run Debug with AddressSanitizer + UndefinedBehaviorSanitizer
cmake -S . -B build-asan -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCREDIT_ENABLE_SANITIZERS=ON \
  -DCREDIT_BUILD_PYTHON=OFF \
  -DCREDIT_BUILD_BENCHMARKS=OFF
cmake --build build-asan
ctest --test-dir build-asan --output-on-failure

# 3. Install Python extension & run parity/pipeline test suite
.venv/bin/pip install --no-build-isolation --no-deps .
.venv/bin/pytest -v

# 4. Run Google Benchmark, Python vs C++ comparison, and Empirical Study
./build-release/bench_solver_copula --benchmark_min_time=0.2s
.venv/bin/python benchmarks/compare_vs_python.py
.venv/bin/python -m structural_credit.pipeline.empirical_study
```

---

## Measured Benchmarks & Empirical Validation (Apple Silicon arm64, 8 Cores / OpenMP)

All numbers below were measured directly on this machine using `-DCMAKE_BUILD_TYPE=Release` (`AppleClang 21.0`, `libomp 22.1.6`, `Eigen 5.0.1`, Python `3.13.5`, `NumPy 2.5.5`, `SciPy 1.18.1`).

### 1. 625,000-System Panel Calibration (`500` firms × `1,250` days)

| Implementation | Mode / Scope | Runtime (ms) | Speedup vs. NumPy | Speedup vs. SciPy |
| :--- | :--- | ---: | ---: | ---: |
| `scipy.optimize.root("hybr")` loop | Scaled from 2,500 systems | 387,988.5 ms | — | 1.0× |
| Vectorized NumPy Newton-Raphson | Fixed 15-iter Merton-only | 168.3 ms | 1.0× | 2,305.6× |
| **C++20 `solve_panel_batch` (1 thread)** | Merton-only (`compute_black_cox=False`) | 288.49 ms | 0.6× | 1,344.9× |
| **C++20 `solve_panel_batch` (1 thread)** | Merton + Black–Cox + Greeks | 421.61 ms | 0.4× | 920.2× |
| **C++20 `solve_panel_batch` (8-thread OpenMP)** | Merton-only (`compute_black_cox=False`) | **57.88 ms** | **2.9×** | **6,702.9×** |
| **C++20 `solve_panel_batch` (8-thread OpenMP)** | Merton + Black–Cox + Greeks | **87.48 ms** | **1.9×** | **4,434.9×** |

- **Numerical Parity (all 625,000 systems):** $\max |\Delta V_0| / V_0 = 6.38 \times 10^{-16}$, $\max |\Delta \sigma_V| / \sigma_V = 8.33 \times 10^{-16}$.
- **Engineering Note:** Single-threaded scalar `std::erfc` + full Armijo backtracking & LM guards (`288.5 ms`) is slightly slower than Apple Accelerate SIMD-vectorized `scipy.special.erfc` inside fixed-step NumPy (`168.3 ms`), whereas 8-thread OpenMP C++ executes zero-copy `solve_panel_batch` in **`57.88 ms`** (**6,703×** faster than SciPy, **2.9×** faster than vectorized NumPy) without temporary array allocations.

### 2. Google Benchmark C++ Microbenchmarks

| Benchmark | Wall Time | CPU Time | Throughput |
| :--- | ---: | ---: | ---: |
| `BM_MertonSingleSolve` | 684 ns | 684 ns | 1.46M/s |
| `BM_MertonPanel625k_1Thread` (+BlackCox) | 415 ms | 415 ms | 1.51M/s |
| `BM_MertonPanel625k_OpenMP` (+BlackCox) | 85.1 ms | 72.0 ms | 8.68M/s CPU |
| `BM_RmtDenoise_N100_T156` | 0.688 ms | 0.633 ms | — |
| `BM_RmtDenoise_N250_T390` | 8.82 ms | 8.69 ms | — |
| `BM_CopulaStudentT_M50_20k_PRNG` | 5.68 ms | 3.02 ms | — |
| `BM_CopulaStudentT_M50_20k_Sobol` | 18.2 ms | 12.2 ms | — |
| `BM_CopulaStudentT_M50_20k_IS` | 6.66 ms | 4.30 ms | — |

### 3. Student-$t$ ($\nu = 4$) Copula 99% ES Variance Reduction (`30` seeds, $M = 50$, $N = 20{,}000$)

| Sampling Scheme | Mean $\text{ES}_{99}$ | Std Dev ($\text{ES}_{99}$) | Variance Reduction | Effective Sample Size (ESS) | Median Runtime |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PRNG + Antithetic (`Xoshiro256**`) | $114.94M | $3.8726M | 1.00× | 100.0% | 4.76 ms |
| Sobol QMC (PCA + Cranley–Patterson) | $115.52M | $1.9056M | 4.13× | 100.0% | 18.64 ms |
| **Common-Factor Importance Sampling** | **$115.12M** | **$1.7813M** | **4.73×** | 48.7% | **5.50 ms** |

### 4. Out-of-Sample RMT VaR Calibration (`N = 100`, `T_est = 156w`, `q = 0.641`, `OOS = 254w`, $\alpha = 1\%$)

| Covariance Estimator (Min-Var MtM Credit Book) | VaR Breaches | Kupiec POF $p$-value | Christoffersen CC $p$-value | Acerbi–Szekely $Z_2$ | Mean Cond. Number |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Raw Sample Correlation ($\hat{C}$) | 51 / 254 (20.08%) | 0.0000 (Reject) | 0.0000 (Reject) | +21.940 | 407.6 |
| **RMT Marchenko–Pastur Denoised** | **1 / 254 (0.39%)** | **0.2684 (Pass)** | **0.5398 (Pass)** | **-0.627** | **21.2** |

---

## Methodological Caveats

1. **Mark-to-Market VaR Backtesting vs. Binary 1Y Defaults:** Kupiec-POF and Christoffersen tests require hundreds of non-overlapping periods for statistical power; testing 1-year binary default events over 10 years provides only 10 independent points. The calibration pipeline therefore validates weekly Mark-to-Market portfolio bond returns ($T = 254$ OOS weeks).
2. **Survivorship Bias Disclosure:** The included empirical pipeline (`python/structural_credit/pipeline/empirical_study.py`) uses reproducible simulated factor economies and strictly verifies zero-lookahead 45-day SEC alignment. Any historical live-market study must source point-in-time index constituents and delisting returns (e.g., CRSP/Compustat/SEC EDGAR XBRL) rather than survivorship-biased free equity feeds.
