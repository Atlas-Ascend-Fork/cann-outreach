// gmm_estep_bench.cpp — correctness check + benchmark driver.
// Usage: gmm_estep_bench [N] [D] [K] [reps]
#include "gmm_estep.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
  int N = argc > 1 ? atoi(argv[1]) : 4000;
  int D = argc > 2 ? atoi(argv[2]) : 128;
  int K = argc > 3 ? atoi(argv[3]) : 64;
  int reps = argc > 4 ? atoi(argv[4]) : 5;
  printf("GMM E-step fused kernel | N=%d D=%d K=%d reps=%d\n", N, D, K, reps);

  Data d = make_data(N, D, K, 42);

  // host tiling precompute (log det per component)
  std::vector<float> logdet(K);
  compute_logdet(d, logdet.data());

  // correctness vs long-double reference
  {
    std::vector<double> rlp, rresp;
    estep_ref(d, rlp, rresp);
    std::vector<float> blp(size_t(N) * K), bresp(size_t(N) * K);
    estep_baseline(d, blp.data(), bresp.data());
    std::vector<float> slp(size_t(N) * K), sresp(size_t(N) * K);
    estep_simd(d, logdet.data(), slp.data(), sresp.data());
    double bmax = 0, smax = 0;
    for (size_t i = 0; i < rlp.size(); ++i) {
      bmax = std::max(bmax, std::abs(double(blp[i]) - rlp[i]));
      smax = std::max(smax, std::abs(double(slp[i]) - rlp[i]));
    }
    printf("[check] log_prob max abs err  baseline=%.3e  simd=%.3e\n", bmax, smax);
    double brmax = 0, srmax = 0;
    for (size_t i = 0; i < rresp.size(); ++i) {
      brmax = std::max(brmax, std::abs(double(bresp[i]) - rresp[i]));
      srmax = std::max(srmax, std::abs(double(sresp[i]) - rresp[i]));
    }
    printf("[check] resp     max abs err  baseline=%.3e  simd=%.3e\n", brmax, srmax);
    if (smax > 1e-3 || srmax > 1e-3) {
      printf("[FAIL] error too large\n");
      return 1;
    }
  }

  // benchmark: best-of-reps
  std::vector<float> lp(size_t(N) * K), resp(size_t(N) * K);
  double tb = 1e9, ts = 1e9;
  for (int r = 0; r < reps; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    estep_baseline(d, lp.data(), resp.data());
    auto t1 = std::chrono::steady_clock::now();
    estep_simd(d, logdet.data(), lp.data(), resp.data());
    auto t2 = std::chrono::steady_clock::now();
    tb = std::min(tb, std::chrono::duration<double, std::milli>(t1 - t0).count());
    ts = std::min(ts, std::chrono::duration<double, std::milli>(t2 - t1).count());
  }
  double flop = double(N) * K * D * 4.0; // sub, div, fma, add per element ~4 flops
  printf("[perf]  baseline %.2f ms (%.2f GFLOP/s)\n", tb, flop / (tb * 1e6));
  printf("[perf]  simd     %.2f ms (%.2f GFLOP/s)\n", ts, flop / (ts * 1e6));
  printf("[perf]  speedup  %.2fx\n", tb / ts);
  return 0;
}
