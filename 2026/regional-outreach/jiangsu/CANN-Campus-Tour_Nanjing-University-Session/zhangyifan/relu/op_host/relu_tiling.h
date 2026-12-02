/**
 * Relu 算子 tiling 定义（与 op_kernel/relu.cpp 中的结构保持一致）
 */
#ifndef RELU_TILING_H
#define RELU_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(ReluTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalNum);   // 张量元素总数
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);    // 每个核需要处理的分片数
    TILING_DATA_FIELD_DEF(uint32_t, tileLength); // 每个分片的元素数（32B 对齐）
    TILING_DATA_FIELD_DEF(uint32_t, lastTail);   // 最后一个分片的实际元素数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Relu, ReluTilingData)

} // namespace optiling

#endif // RELU_TILING_H
