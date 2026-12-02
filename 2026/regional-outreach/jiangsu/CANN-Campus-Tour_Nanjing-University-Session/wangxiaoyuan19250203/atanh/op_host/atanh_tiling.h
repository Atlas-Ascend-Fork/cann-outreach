#ifndef ATANH_TILING_H
#define ATANH_TILING_H

struct AtanhTilingData {
    uint32_t totalLength = 0;  // 总元素个数 N4*N3*N2*N1
    uint32_t tileLength = 0;   // 每个循环处理的元素个数（对齐后）
    uint32_t blockNum = 0;     // 使用到的 AI Core 个数
};

#endif // ATANH_TILING_H
