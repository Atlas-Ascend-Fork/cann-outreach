/**
 * Copyright (c) 2026
 * Gcd123 TilingData 定义（op_host 与 op_kernel 共用）
 *
 * 说明：
 *   1. 使用 CANN tiling data 框架（BEGIN_TILING_DATA_DEF / TILING_DATA_FIELD_DEF），
 *      host 侧 SaveToBuffer 写入、kernel 侧 GET_TILING_DATA 读出，两端布局自动一致。
 *   2. REGISTER_TILING_DATA_CLASS 的第一个参数必须是算子类型名（OpType = Gcd123），
 *      第二个参数是 tiling 结构体名，且约定为 <OpType>TilingData。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    // 广播后的输出形状，右对齐补齐到 4 维，例如 [2,3,1,8] -> [2,3,1,8]
    TILING_DATA_FIELD_DEF_ARR(int32_t, 4, outShape);
    // self 在 4 维输出形状下的累加步长；被广播的维度（输入长度为 1）步长取 0
    TILING_DATA_FIELD_DEF_ARR(int32_t, 4, selfStride);
    // other 在 4 维输出形状下的累加步长
    TILING_DATA_FIELD_DEF_ARR(int32_t, 4, otherStride);
    // 输出元素总数
    TILING_DATA_FIELD_DEF(int32_t, totalLength);
    // 每个 AI Core 负责的元素个数（最后一个 core 可能不足）
    TILING_DATA_FIELD_DEF(int32_t, blockLength);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

}  // namespace optiling

#endif  // GCD123_TILING_H
