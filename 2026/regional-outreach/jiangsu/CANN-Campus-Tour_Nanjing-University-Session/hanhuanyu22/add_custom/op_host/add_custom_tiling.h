#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace AscendC {

/**
 * Tiling 参数结构，Host 侧填充，Kernel 侧读取。
 * NOTE: 该结构以 BINARY 方式在 Host/Device 间传递，需保证两端定义一致。
 */
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 张量元素总数 N2 * N1
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);  // 每次循环搬入/计算的元素数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

} // namespace AscendC

#endif // ADD_CUSTOM_TILING_H
