#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/op_impl_registry.h"
#include "register/op_def_registry.h"

namespace optiling {

// tiling 数据布局（host 写入、device 按同一结构解析）：
//   totalLength : 数据总长度（元素个数，N2*N1，2 维 ND 按一维数据流处理）
//   tileNum     : 单核内分片数
//   blockDim    : 使用 AI Core 数
struct AddCustomTilingData {
    uint32_t totalLength;
    uint32_t tileNum;
    uint32_t blockDim;
};

constexpr int32_t DEFAULT_TILE_NUM = 8;
constexpr int32_t MAX_BLOCK_DIM = 8; // 与实际硬件核数匹配

ge::graphStatus TilingFunc(gert::TilingContext *context);

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
