#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include "kernel_tiling/kernel_tiling.h"

namespace AscendC {
struct AddCustomTilingData {
    uint32_t totalLength; // 元素总数 N2 * N1
    uint32_t tileNum;     // 单核处理的分片数
};
}

#endif // ADD_CUSTOM_TILING_H
