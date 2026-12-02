/*
 * atanh 算子 - tiling 数据结构定义（host/device 共用）
 */
#ifndef ATANH_TILING_H
#define ATANH_TILING_H

struct AtanhTilingData {
    uint32_t totalLength; // 展平后总元素数 N4*N3*N2*N1
    uint32_t tileLength;  // 每次处理长度（32 元素对齐）
};

// device 侧：从 tiling buffer 中还原 tiling 数据
#define GET_TILING_DATA(tilingData, tilingPtr)          \
    AtanhTilingData tilingData;                          \
    do {                                                 \
        const uint32_t *src = (const uint32_t *)(tilingPtr); \
        tilingData.totalLength = src[0];                 \
        tilingData.tileLength = src[1];                  \
    } while (0)

#endif // ATANH_TILING_H
