/**
 * @file gcd123_tiling.h
 * @brief gcd123（Gcd，最大公约数）算子的 Tiling 数据结构定义。
 *
 * 该结构由 Host 侧 Tiling 函数填充，经 GE 下发给 Kernel；Kernel 侧反序列化后直接使用，
 * 因此两侧字段语义必须严格一致：
 *   - outDim0 ~ outDim3        广播之后的输出 Shape（不足 4 维时高位补 1）
 *   - selfStride0 ~ 3          self  在输出各维上的元素步长，广播维固定为 0
 *   - otherStride0 ~ 3         other 在输出各维上的元素步长，广播维固定为 0
 *   - totalLength              输出元素总数
 *   - selfLength/otherLength   两个输入的元素总数（用于设置 GlobalTensor 的缓冲区长度）
 *   - usedBlockNum             实际启动的核数，必须与 TilingContext::SetBlockDim 一致
 *   - selfNeedBroadcast        0 表示 self 与 out 完全同 Shape，可用线性下标直接寻址
 *   - otherNeedBroadcast       0 表示 other 与 out 完全同 Shape
 *
 * 说明：AscendC 的 TilingData 字段通过宏生成 set_xxx / get_xxx 访问函数，
 *       步长与 Shape 使用 4 个独立标量字段表达，便于 Kernel 侧按需展开成数组。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

// 本算子固定处理 4 维数据，[N4, N3, N2, N1]
constexpr uint32_t GCD123_MAX_DIM_NUM = 4;

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    TILING_DATA_FIELD_DEF(uint32_t, usedBlockNum);
    TILING_DATA_FIELD_DEF(uint32_t, selfLength);
    TILING_DATA_FIELD_DEF(uint32_t, otherLength);

    TILING_DATA_FIELD_DEF(uint32_t, outDim0);
    TILING_DATA_FIELD_DEF(uint32_t, outDim1);
    TILING_DATA_FIELD_DEF(uint32_t, outDim2);
    TILING_DATA_FIELD_DEF(uint32_t, outDim3);

    TILING_DATA_FIELD_DEF(uint32_t, selfStride0);
    TILING_DATA_FIELD_DEF(uint32_t, selfStride1);
    TILING_DATA_FIELD_DEF(uint32_t, selfStride2);
    TILING_DATA_FIELD_DEF(uint32_t, selfStride3);

    TILING_DATA_FIELD_DEF(uint32_t, otherStride0);
    TILING_DATA_FIELD_DEF(uint32_t, otherStride1);
    TILING_DATA_FIELD_DEF(uint32_t, otherStride2);
    TILING_DATA_FIELD_DEF(uint32_t, otherStride3);

    TILING_DATA_FIELD_DEF(uint32_t, selfNeedBroadcast);
    TILING_DATA_FIELD_DEF(uint32_t, otherNeedBroadcast);
END_TILING_DATA_DEF

// 把 TilingData 与算子类型 Gcd123 绑定，Kernel 侧才能按类型反序列化
REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

} // namespace optiling

#endif // GCD123_TILING_H
