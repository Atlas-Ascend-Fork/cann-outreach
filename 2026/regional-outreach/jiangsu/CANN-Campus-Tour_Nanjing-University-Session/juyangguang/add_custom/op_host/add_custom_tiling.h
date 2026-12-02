#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#ifdef __cplusplus
extern "C" {
#endif

// tiling 结构：由 host 侧填充，kernel 侧通过 GET_TILING_DATA 读取
struct AddCustomTilingData {
    uint32_t totalLength; // 2 维张量 [N2, N1] 拉平后的元素总数 N2*N1
};

#ifdef __cplusplus
}
#endif

#endif // ADD_CUSTOM_TILING_H
