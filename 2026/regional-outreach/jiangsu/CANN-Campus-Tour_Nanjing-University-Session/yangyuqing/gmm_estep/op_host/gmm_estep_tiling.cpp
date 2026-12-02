// gmm_estep_tiling.cpp — host-side tiling precompute for the GMM E-step operator.
// In the real Ascend C project this corresponds to op_host tiling logic:
// scalar quantities (here log(det Sigma) per component) are computed once on
// the host and handed to the kernel, instead of being recomputed per row.
#include "gmm_estep.h"

#include <cmath>

// log(det Sigma_k) for each component k; var[k*D + i] must be > 0
void compute_logdet(const Data& d, float* logdet) {
  for (int k = 0; k < d.K; ++k) {
    float s = 0.f;
    for (int i = 0; i < d.D; ++i) s += std::log(d.var[size_t(k) * d.D + i]);
    logdet[k] = s;
  }
}
