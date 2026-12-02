// gmm_estep.h — GMM E-step fused operator (CPU simulation of Ascend C model)
#ifndef GMM_ESTEP_H
#define GMM_ESTEP_H

#include <cstdint>
#include <vector>

// Operator: GmmEStep(X[N x D], mu[K x D], var[K x D], logpi[K])
//           -> log_prob[N x K]  (weighted gaussian log pdf, one per component)
//           -> resp[N x K]      (responsibilities, softmax over K)
// Fuses: distance -> gaussian logpdf -> LogSumExp -> normalize, single pass.

constexpr double kLog2Pi = 1.837877066409345483560659472811; // log(2*pi)

struct Data {
  int N, D, K;
  std::vector<float> X;    // N*D
  std::vector<float> mu;   // K*D
  std::vector<float> var;  // K*D, > 0
  std::vector<float> w;    // K, log prior
};

Data make_data(int N, int D, int K, uint64_t seed);

// host tiling precompute: log(det Sigma_k) per component k
void compute_logdet(const Data& d, float* logdet);

// long-double reference, correctness oracle only
void estep_ref(const Data& d, std::vector<double>& lp, std::vector<double>& resp);

// baseline: naive scalar, multi-pass like existing library implementations
void estep_baseline(const Data& d, float* lp, float* resp);

// optimized kernel: AVX2+FMA, X row resident in simulated UB tile,
// per-k vector accumulators, one write per output element.
// logdet (host tiling precompute) is passed in by the caller.
void estep_simd(const Data& d, const float* logdet, float* lp, float* resp);

#endif // GMM_ESTEP_H
