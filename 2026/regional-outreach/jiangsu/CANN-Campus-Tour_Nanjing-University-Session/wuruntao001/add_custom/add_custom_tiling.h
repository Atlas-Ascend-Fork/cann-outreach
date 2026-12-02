#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

struct TilingData {
    uint32_t totalLength;  // 张量元素总个数
    uint32_t tileNum;     // 每个核需要循环处理的次数
};

#endif // ADD_CUSTOM_TILING_H
