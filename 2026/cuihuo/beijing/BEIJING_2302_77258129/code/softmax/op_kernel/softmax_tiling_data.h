#ifndef SOFTMAX_TILING_DATA_H
#define SOFTMAX_TILING_DATA_H
#include <cstdint>
struct SoftmaxTilingData {
 int64_t totalNum=0, blockFactor=1, ubFactor=4096;
 int64_t outer=1, axis=1, inner=1;
};
#endif
