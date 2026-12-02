#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include "kernel_tiling/kernel_tiling.h"

struct AddCustomTilingData {
    uint32_t totalLength; // 总元素数
    uint32_t blockLength; // 每核处理元素数
    uint32_t tileNum;     // 每核分块数
};
#endif
