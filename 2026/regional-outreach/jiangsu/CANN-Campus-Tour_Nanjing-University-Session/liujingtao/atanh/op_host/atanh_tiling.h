/**
 * atanh 算子 Tiling 配置定义
 *
 * 功能: 定义算子的分块策略、tiling 参数结构体
 * 数据类型: float16
 * Shape: 4 维 [N4, N3, N2, N1]
 */
#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AtanhTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalSize);        // 输入总元素数
    TILING_DATA_FIELD_DEF(uint32_t, perBlockIter);     // 每个 block 迭代次数
    TILING_DATA_FIELD_DEF(uint32_t, numBlocks);        // 总块数
    TILING_DATA_FIELD_DEF(uint32_t, blockSize);        // 每块处理的元素数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Atanh, AtanhTilingData)

struct AtanhCompileInfo {
    uint32_t coreNum;  // AI Core 数量
};

}  // namespace optiling

#endif  // ATANH_TILING_H