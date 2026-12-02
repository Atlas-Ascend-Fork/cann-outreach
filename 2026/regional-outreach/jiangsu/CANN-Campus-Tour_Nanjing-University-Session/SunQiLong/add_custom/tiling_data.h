/**
 * tiling_data.h — Tiling 结构定义（Kernel/Host 共享）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

struct AddCustomTilingData {
    uint32_t totalLength; // 张量元素总数 N2 * N1
    uint32_t tileLength;  // 每片元素数
};

#define GET_TILING_DATA(tiling, tilingData, tilingStruct)      \
    tilingStruct tilingData;                                    \
    auto ret = memcpy_s(&tilingData, sizeof(tilingStruct),      \
                        tiling, sizeof(tilingStruct));          \
    (void)ret;
#endif
