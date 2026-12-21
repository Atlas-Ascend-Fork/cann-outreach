/**
 * add_custom 算子 Kernel 侧 tiling 参数结构
 *
 * Host 侧 TilingFunc 计算完成后，经 GetIfOutShape / GetIfInOutShape 接口
 * 将 tiling 参数随 Kernel 启动下发，Kernel 侧通过 GetIfOutShape 读取。
 */
#ifndef ADD_CUSTOM_TILING_H_
#define ADD_CUSTOM_TILING_H_

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    // x、y、z 三个张量共同的元素总数，N2 * N1（Host 侧按 2 维 Shape 计算）
    TILING_DATA_FIELD_DEF(uint64_t, totalEltCount);
    // 内维长度 N1（保留用于调试与扩展对齐策略）
    TILING_DATA_FIELD_DEF(uint32_t, innerDimSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H_
