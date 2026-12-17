from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import root
from scipy.special import erfc
from scipy.stats import norm

import structural_credit as sc


def norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    return 0.5 * erfc(-x / math.sqrt(2.0))


def norm_pdf_vec(x: np.ndarray) -> np.ndarray:
    return (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * x * x)


def vectorized_numpy_merton(
    e0: np.ndarray,
    sigma_e: np.ndarray,
    d: np.ndarray,
    r: np.ndarray,
    t: np.ndarray,
    max_iter: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fair vectorized NumPy baseline solving all N coupled Merton systems simultaneously
    in log-space (u, w) using the exact same analytical 2x2 Jacobian.
    """
    delta = d / e0
    ln_delta = np.log(delta)
    sqrt_t = np.sqrt(t)
    disc_delta = delta * np.exp(-r * t)

    v_init = e0 + d
    sigma_init = np.maximum(1e-4, sigma_e * (e0 / v_init))
    u = np.log(v_init / e0)
    w = np.log(sigma_init)

    inv_sqrt_t = 1.0 / sqrt_t
    for _ in range(max_iter):
        u_c = np.clip(u, -50.0, 50.0)
        w_c = np.clip(w, -15.0, 5.0)
        v = np.exp(u_c)
        sig = np.exp(w_c)
        d1 = (u_c - ln_delta + (r + 0.5 * sig * sig) * t) / (sig * sqrt_t)
        d2 = d1 - sig * sqrt_t
        n1 = norm_cdf_vec(d1)
        n2 = norm_cdf_vec(d2)
        phi1 = norm_pdf_vec(d1)
        vs = v * sig

        f1 = v * n1 - disc_delta * n2 - 1.0
        f2 = vs * n1 - sigma_e

        if np.max(f1 * f1 + f2 * f2) < 1e-22:
            break

        j11 = v * n1
        j12 = vs * phi1 * sqrt_t
        j21 = vs * n1 + (v * phi1) * inv_sqrt_t
        j22 = vs * (n1 - d2 * phi1)

        det = j11 * j22 - j12 * j21
        safe_det = np.where(np.abs(det) > 1e-18, det, 1.0)
        du = -(j22 * f1 - j12 * f2) / safe_det
        dw = -(-j21 * f1 + j11 * f2) / safe_det

        step_norm = du * du + dw * dw
        scale = np.where(step_norm > 4.0, 2.0 / np.sqrt(np.maximum(step_norm, 1e-12)), 1.0)
        u = u_c + scale * du
        w = w_c + scale * dw

    return e0 * np.exp(np.clip(u, -50.0, 50.0)), np.exp(np.clip(w, -15.0, 5.0))


def scipy_merton_loop(
    e0: np.ndarray, sigma_e: np.ndarray, d: np.ndarray, r: np.ndarray, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n = len(e0)
    v0_out = np.empty(n, dtype=np.float64)
    sv_out = np.empty(n, dtype=np.float64)
    for i in range(n):
        ei = float(e0[i])
        si = float(sigma_e[i])
        di = float(d[i])
        ri = float(r[i])
        ti = float(t[i])
        delta = di / ei
        ln_delta = math.log(delta)
        sqrt_t = math.sqrt(ti)
        disc_delta = delta * math.exp(-ri * ti)

        def fun(x: np.ndarray) -> np.ndarray:
            v = math.exp(x[0])
            sg = math.exp(x[1])
            d1 = (x[0] - ln_delta + (ri + 0.5 * sg * sg) * ti) / (sg * sqrt_t)
            d2 = d1 - sg * sqrt_t
            return np.array([v * norm.cdf(d1) - disc_delta * norm.cdf(d2) - 1.0, v * sg * norm.cdf(d1) - si])

        x0 = np.array([math.log((ei + di) / ei), math.log(si * ei / (ei + di))])
        res = root(fun, x0, method="hybr", tol=1e-12)
        v0_out[i] = ei * math.exp(float(res.x[0]))
        sv_out[i] = math.exp(float(res.x[1]))
    return v0_out, sv_out


def main() -> None:
    n_panel = 625_000  # 500 issuers x 1,250 trading days
    rng = np.random.default_rng(42)
    e0 = rng.uniform(5e9, 5e11, size=n_panel).astype(np.float64)
    se = rng.uniform(0.18, 0.65, size=n_panel).astype(np.float64)
    d = (e0 * rng.uniform(0.10, 1.15, size=n_panel)).astype(np.float64)
    r = rng.uniform(0.02, 0.05, size=n_panel).astype(np.float64)
    t = np.ones(n_panel, dtype=np.float64)

    # 1. SciPy loop baseline on 2,500 samples -> linearly scaled to 625,000
    n_sub = 2_500
    t0 = time.perf_counter()
    scipy_merton_loop(e0[:n_sub], se[:n_sub], d[:n_sub], r[:n_sub], t[:n_sub])
    dt_scipy_sub = time.perf_counter() - t0
    dt_scipy_est = dt_scipy_sub * (n_panel / n_sub)

    # 2. Vectorized NumPy Newton-Raphson (full 625,000 systems, warmup + best of 3)
    _ = vectorized_numpy_merton(e0[:2048], se[:2048], d[:2048], r[:2048], t[:2048])
    dt_numpy = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        v0_np, sv_np = vectorized_numpy_merton(e0, se, d, r, t)
        dt_numpy = min(dt_numpy, time.perf_counter() - t0)

    # 3. C++20 Single-Threaded via nanobind (with and without Black-Cox)
    _ = sc.solve_panel_batch(e0[:2048], se[:2048], d[:2048], r[:2048], t[:2048], num_threads=1)
    best_cpp_1t_merton = float("inf")
    best_cpp_1t_full = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        _ = sc.solve_panel_batch(e0, se, d, r, t, compute_black_cox=False, num_threads=1)
        best_cpp_1t_merton = min(best_cpp_1t_merton, time.perf_counter() - t0)

        t0 = time.perf_counter()
        out_1t = sc.solve_panel_batch(e0, se, d, r, t, compute_black_cox=True, num_threads=1)
        best_cpp_1t_full = min(best_cpp_1t_full, time.perf_counter() - t0)

    # 4. C++20 OpenMP Multithreaded via nanobind
    _ = sc.solve_panel_batch(e0[:2048], se[:2048], d[:2048], r[:2048], t[:2048], num_threads=0)
    best_cpp_omp_merton = float("inf")
    best_cpp_omp_full = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        _ = sc.solve_panel_batch(e0, se, d, r, t, compute_black_cox=False, num_threads=0)
        best_cpp_omp_merton = min(best_cpp_omp_merton, time.perf_counter() - t0)

        t0 = time.perf_counter()
        out_omp = sc.solve_panel_batch(e0, se, d, r, t, compute_black_cox=True, num_threads=0)
        best_cpp_omp_full = min(best_cpp_omp_full, time.perf_counter() - t0)

    max_rel_v0 = float(np.max(np.abs(out_omp["v0"] - v0_np) / v0_np))
    max_rel_sv = float(np.max(np.abs(out_omp["sigma_v"] - sv_np) / sv_np))
    assert max_rel_v0 < 1e-9, f"NumPy parity mismatch v0: {max_rel_v0}"
    assert max_rel_sv < 1e-9, f"NumPy parity mismatch sv: {max_rel_sv}"
    assert float(np.max(np.abs(out_1t["v0"] - out_omp["v0"]))) == 0.0

    print("=== 625,000-System Merton Calibration Benchmark (500 firms x 1,250 days) ===")
    print(f"OpenMP enabled: {sc.has_openmp()}, max_threads: {sc.max_threads()}")
    print(f"SciPy hybr loop (scaled from {n_sub})     : {dt_scipy_est * 1000:10.1f} ms")
    print(f"Vectorized NumPy Newton (Merton only)    : {dt_numpy * 1000:10.1f} ms  ({dt_scipy_est / dt_numpy:6.1f}x vs SciPy)")
    print(f"C++20 batch (1 thread,  Merton only)     : {best_cpp_1t_merton * 1000:10.2f} ms  ({dt_numpy / best_cpp_1t_merton:6.1f}x vs NumPy, {dt_scipy_est / best_cpp_1t_merton:6.1f}x vs SciPy)")
    print(f"C++20 batch (1 thread,  Merton+BlackCox) : {best_cpp_1t_full * 1000:10.2f} ms  ({dt_numpy / best_cpp_1t_full:6.1f}x vs NumPy, {dt_scipy_est / best_cpp_1t_full:6.1f}x vs SciPy)")
    print(f"C++20 batch (OpenMP,    Merton only)     : {best_cpp_omp_merton * 1000:10.2f} ms  ({dt_numpy / best_cpp_omp_merton:6.1f}x vs NumPy, {dt_scipy_est / best_cpp_omp_merton:6.1f}x vs SciPy)")
    print(f"C++20 batch (OpenMP,    Merton+BlackCox) : {best_cpp_omp_full * 1000:10.2f} ms  ({dt_numpy / best_cpp_omp_full:6.1f}x vs NumPy, {dt_scipy_est / best_cpp_omp_full:6.1f}x vs SciPy)")
    print(f"Max relative diff vs NumPy (625k)        : v0={max_rel_v0:.2e}, sigma_v={max_rel_sv:.2e}")

    # 5. Copula 99% Expected Shortfall Variance Reduction (30 seeds, M=50, N=20,000)
    m = 50
    notionals = np.full(m, 10e6, dtype=np.float64)
    recoveries = np.full(m, 0.40, dtype=np.float64)
    pds = np.linspace(0.004, 0.018, m, dtype=np.float64)
    corr = np.full((m, m), 0.35, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)

    print("\n=== Student-t (df=4) Copula 99% ES Variance Reduction (30 seeds, M=50, N=20,000) ===")
    prng_var = None
    for label, scheme in (
        ("PRNG + Antithetic", "prng"),
        ("Sobol QMC (PCA)", "sobol"),
        ("Importance Sampling", "importance_sampling"),
    ):
        vals, times, ess_list = [], [], []
        for s in range(30):
            ts = time.perf_counter()
            r_mc = sc.simulate_copula_var(
                notionals, recoveries, pds, corr,
                copula="student_t", sampling=scheme, num_trials=20000, t_df=4.0, seed=500 + s
            )
            times.append(time.perf_counter() - ts)
            vals.append(r_mc.es_99)
            ess_list.append(r_mc.ess_ratio)
        mean_es = float(np.mean(vals))
        std_es = float(np.std(vals, ddof=1))
        var_es = std_es ** 2
        if prng_var is None:
            prng_var = var_es
        vr = prng_var / var_es if var_es > 0 else 0.0
        print(
            f"  {label:20s} | ES99=${mean_es/1e6:7.3f}M | std=${std_es/1e6:6.4f}M | "
            f"VR={vr:6.2f}x | ESS={np.mean(ess_list)*100:5.1f}% | time={np.median(times)*1000:5.2f} ms"
        )


if __name__ == "__main__":
    main()
