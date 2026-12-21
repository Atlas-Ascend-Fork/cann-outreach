#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    // 张量维度
    TILING_DATA_FIELD_DEF(int64_t, totalNum);     // 总元素数 N2 * N1
    TILING_DATA_FIELD_DEF(int64_t, N1);             // 列数
    TILING_DATA_FIELD_DEF(int64_t, N2);             // 行数

    // 分块参数
    TILING_DATA_FIELD_DEF(uint32_t, eachIter);     // 每迭代处理元素数
    TILING_DATA_FIELD_DEF(uint32_t, tailNum);     // 尾部剩余元素数
    TILING_DATA_FIELD_DEF(uint32_t, loopNum);     // 循环次数
    TILING_DATA_FIELD_DEF(uint32_t, coreNum);     // 核数
    TILING_DATA_FIELD_DEF(uint32_t, singleCoreLoop); // 单核循环次数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H