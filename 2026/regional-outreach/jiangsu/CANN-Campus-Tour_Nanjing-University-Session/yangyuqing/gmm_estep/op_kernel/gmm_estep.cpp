// gmm_estep.cpp — kernel implementations for the GMM E-step fused operator.
// CPU simulation of the Ascend C vector programming model (UB tiling,
// vector accumulators, fused single-pass kernel) using AVX2/FMA.
#include "gmm_estep.h"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

Data make_data(int N, int D, int K, uint64_t seed) {
  Data d{N, D, K, {}, {}, {}, {}};
  d.X.resize(size_t(N) * D);
  d.mu.resize(size_t(K) * D);
  d.var.resize(size_t(K) * D);
  d.w.resize(K);
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> g(0.f, 1.f);
  std::uniform_real_distribution<float> u(0.5f, 2.f);
  for (auto& v : d.X) v = g(rng);
  for (auto& v : d.mu) v = g(rng);
  for (auto& v : d.var) v = u(rng);
  for (auto& v : d.w) v = g(rng);
  return d;
}

// ---------- reference (long double, for correctness only) ----------
void estep_ref(const Data& d, std::vector<double>& lp, std::vector<double>& resp) {
  const int N = d.N, D = d.D, K = d.K;
  lp.assign(size_t(N) * K, 0.0);
  resp.assign(size_t(N) * K, 0.0);
  for (int n = 0; n < N; ++n) {
    std::vector<long double> logp(K);
    long double m = -1e300L;
    for (int k = 0; k < K; ++k) {
      long double acc = 0.0L, det = 0.0L;
      for (int i = 0; i < D; ++i) {
        long double diff = (long double)d.X[size_t(n) * D + i] - d.mu[size_t(k) * D + i];
        long double v = d.var[size_t(k) * D + i];
        acc += diff * diff / v;
        det += std::log(v);
      }
      logp[k] = (long double)d.w[k] - 0.5L * (acc + det + (long double)D * (long double)kLog2Pi);
      if (logp[k] > m) m = logp[k];
    }
    long double s = 0.0L;
    for (int k = 0; k < K; ++k) s += std::exp(logp[k] - m);
    for (int k = 0; k < K; ++k) {
      lp[size_t(n) * K + k] = (double)logp[k];
      resp[size_t(n) * K + k] = (double)std::exp(logp[k] - m) / (double)s;
    }
  }
}

// ---------- baseline: naive scalar, multi-pass like existing libraries ----------
void estep_baseline(const Data& d, float* lp, float* resp) {
  const int N = d.N, D = d.D, K = d.K;
  for (int n = 0; n < N; ++n) {
    float m = -1e30f;
    for (int k = 0; k < K; ++k) {
      float acc = 0.f, det = 0.f;
      const float* x = &d.X[size_t(n) * D];
      const float* mu = &d.mu[size_t(k) * D];
      const float* var = &d.var[size_t(k) * D];
      for (int i = 0; i < D; ++i) {
        float diff = x[i] - mu[i];
        acc += diff * diff / var[i];
        det += std::log(var[i]); // recomputed per row — a known baseline cost
      }
      lp[size_t(n) * K + k] = d.w[k] - 0.5f * (acc + det + float(D) * float(kLog2Pi));
      if (lp[size_t(n) * K + k] > m) m = lp[size_t(n) * K + k];
    }
    float s = 0.f;
    for (int k = 0; k < K; ++k) s += std::exp(lp[size_t(n) * K + k] - m);
    for (int k = 0; k < K; ++k)
      resp[size_t(n) * K + k] = std::exp(lp[size_t(n) * K + k] - m) / s;
  }
}

// ---------- optimized kernel: AVX2+FMA ----------
// Mirrors the Ascend C vector kernel structure: the X row is hoisted into a
// simulated UB tile once, per-k distance accumulators stay in vector lanes,
// and each output element is written exactly once (fused normalize pass).
void estep_simd(const Data& d, const float* logdet, float* lp, float* resp) {
  const int N = d.N, D = d.D, K = d.K;
  constexpr size_t kLanes = 8;
  std::vector<float> xbuf(D); // simulated UB tile for the X row
  for (int n = 0; n < N; ++n) {
    std::memcpy(xbuf.data(), &d.X[size_t(n) * D], sizeof(float) * size_t(D));
    float m = -1e30f;
    for (int k = 0; k < K; ++k) {
      const float* mu = &d.mu[size_t(k) * D];
      const float* var = &d.var[size_t(k) * D];
      __m256 acc = _mm256_setzero_ps();
      size_t i = 0;
      const size_t end = size_t(D) / kLanes * kLanes;
      for (; i < end; i += kLanes) {
        __m256 xv = _mm256_loadu_ps(&xbuf[i]);
        __m256 mv = _mm256_loadu_ps(&mu[i]);
        __m256 vv = _mm256_loadu_ps(&var[i]);
        __m256 diff = _mm256_sub_ps(xv, mv);
        acc = _mm256_fmadd_ps(_mm256_div_ps(diff, vv), diff, acc); // diff^2/var, FMA
      }
      __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
      __m128 s4 = _mm_add_ps(lo, hi);
      s4 = _mm_hadd_ps(s4, s4);
      s4 = _mm_hadd_ps(s4, s4);
      float a = _mm_cvtss_f32(s4);
      for (; i < size_t(D); ++i) { // scalar tail
        float diff = xbuf[i] - mu[i];
        a += diff * diff / var[i];
      }
      lp[size_t(n) * K + k] =
          d.w[k] - 0.5f * (a + logdet[k] + float(D) * float(kLog2Pi));
      if (lp[size_t(n) * K + k] > m) m = lp[size_t(n) * K + k];
    }
    // fused normalize pass (K is small; scalar is fine)
    float s = 0.f;
    for (int k = 0; k < K; ++k) s += std::exp(lp[size_t(n) * K + k] - m);
    for (int k = 0; k < K; ++k)
      resp[size_t(n) * K + k] = std::exp(lp[size_t(n) * K + k] - m) / s;
  }
}
