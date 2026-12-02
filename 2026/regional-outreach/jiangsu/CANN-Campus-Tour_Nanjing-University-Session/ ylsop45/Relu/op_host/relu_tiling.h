#ifndef RELU_TILING_H
#define RELU_TILING_H

#include <cstdint>

namespace AscendC {

/**
 * Tiling 数据结构，Host 侧填充后透传给 Kernel 侧。
 * 注意：该结构体会通过 GetRawTilingData 拷贝到 device，字段需保持基本类型对齐。
 */
struct ReluTilingData {
    uint32_t totalLen;      // 所有元素总个数（4 维相乘）
    uint32_t formerLength;  // 每个核（非尾核）处理的元素个数
    uint32_t tailLength;    // 尾核处理的元素个数
    uint32_t formerNum;     // 非尾核数量
    uint32_t tailNum;       // 尾核数量
    uint32_t tileLength;    // 每次循环搬运/计算的元素个数（buffer 对齐后）
    uint32_t loopCount;     // 每个核内的循环次数
};

} // namespace AscendC

#endif // RELU_TILING_H
