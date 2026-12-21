/**
 * add_custom 算子 Host 侧 tiling 参数结构
 *
 * 与 op_kernel/add_custom_tiling.h 保持一致，供 Host 侧 TilingFunc
 * 构造下发参数与 Kernel 侧读取使用。
 */
#ifndef ADD_CUSTOM_TILING_H_
#define ADD_CUSTOM_TILING_H_

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    // x、y、z 三个张量共同的元素总数，N2 * N1
    TILING_DATA_FIELD_DEF(uint64_t, totalEltCount);
    // 内维长度 N1
    TILING_DATA_FIELD_DEF(uint32_t, innerDimSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H_
