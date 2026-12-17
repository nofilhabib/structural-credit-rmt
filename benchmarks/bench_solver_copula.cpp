#include <benchmark/benchmark.h>

#include <Eigen/Dense>
#include <cstdint>
#include <random>
#include <vector>

#include "credit/copula_mc.hpp"
#include "credit/merton_solver.hpp"
#include "credit/rmt_denoiser.hpp"

namespace {

struct PanelFixture {
  std::size_t n{625000};
  std::vector<double> e0, se, d, r, t;
  std::vector<double> v0, sv, d1, d2, dd, pd, sp, bc_pd, bc_sp, ed, bd, res;
  std::vector<std::uint8_t> conv;

  PanelFixture() : e0(n), se(n), d(n), r(n), t(n),
                   v0(n), sv(n), d1(n), d2(n), dd(n), pd(n), sp(n),
                   bc_pd(n), bc_sp(n), ed(n), bd(n), res(n), conv(n) {
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u_e(5e9, 5e11);
    std::uniform_real_distribution<double> u_se(0.18, 0.65);
    std::uniform_real_distribution<double> u_lev(0.10, 1.15);
    std::uniform_real_distribution<double> u_r(0.02, 0.05);
    for (std::size_t i = 0; i < n; ++i) {
      e0[i] = u_e(rng);
      se[i] = u_se(rng);
      d[i] = e0[i] * u_lev(rng);
      r[i] = u_r(rng);
      t[i] = 1.0;
    }
  }

  credit::PanelBatchOutput output() {
    return credit::PanelBatchOutput{
        .v0 = v0.data(),
        .sigma_v = sv.data(),
        .d1 = d1.data(),
        .d2 = d2.data(),
        .dd_risk_neutral = dd.data(),
        .pd_risk_neutral = pd.data(),
        .implied_spread_bps = sp.data(),
        .black_cox_pd_rn = bc_pd.data(),
        .black_cox_spread_bps = bc_sp.data(),
        .equity_delta = ed.data(),
        .debt_delta = bd.data(),
        .residual_norm = res.data(),
        .converged = conv.data(),
    };
  }
};

const PanelFixture& get_panel_fixture() {
  static const PanelFixture fix;
  return fix;
}

Eigen::MatrixXd make_corr(int n, double rho) {
  Eigen::MatrixXd c = Eigen::MatrixXd::Constant(n, n, rho);
  c.diagonal().setOnes();
  return c;
}

}  // namespace

static void BM_MertonSingleSolve(benchmark::State& state) {
  credit::MertonInput inp;
  inp.equity_value = 60.0e9;
  inp.equity_vol = 0.34;
  inp.default_point = 32.0e9;
  inp.risk_free_rate = 0.042;
  inp.horizon_years = 1.0;
  for (auto _ : state) {
    auto res = credit::solve_merton(inp, true);
    benchmark::DoNotOptimize(res);
  }
}
BENCHMARK(BM_MertonSingleSolve);

static void BM_MertonPanel625k_1Thread(benchmark::State& state) {
  const auto& f = get_panel_fixture();
  PanelFixture writable = f;
  for (auto _ : state) {
    credit::solve_panel_batch(f.e0.data(), f.se.data(), f.d.data(), f.r.data(), f.t.data(),
                              f.n, writable.output(), true, 0.40, 1);
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(f.n));
}
BENCHMARK(BM_MertonPanel625k_1Thread)->Unit(benchmark::kMillisecond);

static void BM_MertonPanel625k_OpenMP(benchmark::State& state) {
  const auto& f = get_panel_fixture();
  PanelFixture writable = f;
  for (auto _ : state) {
    credit::solve_panel_batch(f.e0.data(), f.se.data(), f.d.data(), f.r.data(), f.t.data(),
                              f.n, writable.output(), true, 0.40, 0);
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(f.n));
}
BENCHMARK(BM_MertonPanel625k_OpenMP)->Unit(benchmark::kMillisecond);

static void BM_RmtDenoise_N100_T156(benchmark::State& state) {
  const Eigen::MatrixXd c = make_corr(100, 0.30);
  for (auto _ : state) {
    auto res = credit::denoise_correlation_rmt(c, 156);
    benchmark::DoNotOptimize(res);
  }
}
BENCHMARK(BM_RmtDenoise_N100_T156)->Unit(benchmark::kMillisecond);

static void BM_RmtDenoise_N250_T390(benchmark::State& state) {
  const Eigen::MatrixXd c = make_corr(250, 0.30);
  for (auto _ : state) {
    auto res = credit::denoise_correlation_rmt(c, 390);
    benchmark::DoNotOptimize(res);
  }
}
BENCHMARK(BM_RmtDenoise_N250_T390)->Unit(benchmark::kMillisecond);

static void BM_CopulaStudentT_M50_20k(benchmark::State& state, credit::SamplingScheme scheme) {
  constexpr int m = 50;
  std::vector<double> not_vec(m, 1e6);
  std::vector<double> rec_vec(m, 0.40);
  std::vector<double> pd_vec(m, 0.012);
  const Eigen::MatrixXd c = make_corr(m, 0.35);

  credit::CopulaConfig cfg;
  cfg.copula = credit::CopulaType::StudentT;
  cfg.sampling = scheme;
  cfg.num_trials = 20000;
  cfg.t_df = 4.0;
  cfg.seed = 42;

  for (auto _ : state) {
    auto res = credit::simulate_copula_var(not_vec, rec_vec, pd_vec, c, cfg);
    benchmark::DoNotOptimize(res);
  }
}

static void BM_CopulaStudentT_M50_20k_PRNG(benchmark::State& state) {
  BM_CopulaStudentT_M50_20k(state, credit::SamplingScheme::PseudoRandomAntithetic);
}
BENCHMARK(BM_CopulaStudentT_M50_20k_PRNG)->Unit(benchmark::kMillisecond);

static void BM_CopulaStudentT_M50_20k_Sobol(benchmark::State& state) {
  BM_CopulaStudentT_M50_20k(state, credit::SamplingScheme::SobolQMC);
}
BENCHMARK(BM_CopulaStudentT_M50_20k_Sobol)->Unit(benchmark::kMillisecond);

static void BM_CopulaStudentT_M50_20k_IS(benchmark::State& state) {
  BM_CopulaStudentT_M50_20k(state, credit::SamplingScheme::ImportanceSampling);
}
BENCHMARK(BM_CopulaStudentT_M50_20k_IS)->Unit(benchmark::kMillisecond);

BENCHMARK_MAIN();
