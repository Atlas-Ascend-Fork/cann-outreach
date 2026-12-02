#ifndef ATANH_TILING_H
#define ATANH_TILING_H

/*
 * atanh 算子 TilingData 结构
 * Host 侧（op_host/atanh.cpp）负责填充，Kernel 侧（op_kernel/atanh.cpp）读取。
 * 两边必须保持完全一致。
 */
struct AtanhTilingData {
    uint32_t totalLength;    // 输入元素总数，即 N4*N3*N2*N1
    uint32_t perCoreLength;  // 每个 AI Core 处理的元素数（已按 16 对齐）
    uint32_t tileLength;     // 每次循环搬运/计算的元素数（按 16 对齐，32 字节对齐）
    uint32_t bufferNum;      // double buffer 深度
};

#endif // ATANH_TILING_H
