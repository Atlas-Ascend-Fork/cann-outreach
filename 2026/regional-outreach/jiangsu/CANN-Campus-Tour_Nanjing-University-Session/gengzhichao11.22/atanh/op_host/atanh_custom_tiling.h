#ifndef ATANH_CUSTOM_TILING_H
#define ATANH_CUSTOM_TILING_H

struct AtanhCustomTilingData {
    uint32_t totalLength;  // 总元素数 = N4 * N3 * N2 * N1
    uint32_t tileNum;      // 切分块数
};

#endif  // ATANH_CUSTOM_TILING_H
