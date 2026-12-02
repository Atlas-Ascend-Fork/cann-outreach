#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

struct AddCustomTilingData {
    uint32_t totalLength;  // 元素总数
    uint32_t tileLength;   // 每个核每次处理的元素数
};

#endif // ADD_CUSTOM_TILING_H
