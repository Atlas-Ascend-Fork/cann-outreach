#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "kernel_tiling/kernel_tiling.h"

#pragma pack(push, 1)
struct AddCustomTilingData {
    uint32_t totalLength;  // 单个Core需要处理的数据总长度（元素个数）
    uint32_t tileNum;      // 每个Core内部的循环次数（分片数）
};
#pragma pack(pop)

#endif  // ADD_CUSTOM_TILING_H
