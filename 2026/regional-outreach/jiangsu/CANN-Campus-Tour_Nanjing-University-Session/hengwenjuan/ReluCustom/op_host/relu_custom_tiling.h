/*!
 * \file relu_custom_tiling.h
 * \brief Relu 算子 Tiling 数据结构定义（Host 侧 Tiling 写入，Kernel 侧读取）
 *
 * 输入 x: 4D [N4, N3, N2, N1], ND 格式, float16
 * 输出 y: 与 x 同 shape、同 dtype
 */
#ifndef RELU_CUSTOM_TILING_H
#define RELU_CUSTOM_TILING_H

#include <cstdint>

struct ReluCustomTilingData {
    uint32_t totalLength;   // 输入总元素数
    uint32_t mainLen;       // 向量化对齐后的长度（32 的倍数，half 每向量 32 个元素）
    uint32_t tailLen;       // 尾部元素数（< 32，由 0 号核用标量处理）
    uint32_t blockLen;      // 每个核负责的元素数（32 的倍数，末块可能不足）
    uint32_t tileLength;    // 单次 Tile 搬运/计算的元素数（32 的倍数，<= 64K 元素）
    uint32_t numBlocks;     // 启动的 AI Core 数量
};

#endif // RELU_CUSTOM_TILING_H
