/**
 * add_custom_tiling.h
 * add_custom 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共享）。
 *
 * 数学公式：z = x + y
 * 输入/输出均为 2 维张量 [N2, N1]，float16，ND 格式。
 */
#ifndef ADD_CUSTOM_TILING_H_
#define ADD_CUSTOM_TILING_H_

#include <cstdint>

namespace AscendC {
namespace op {

// 单核每次搬移/计算的数据量上限（单位：FP16 元素个数）。
// 受限于 L1/L0 缓冲容量与单核地址空间，取 64KB 对应 32K 个 half。
constexpr uint32_t ADD_CUSTOM_MAX_ELEMS_PER_CORE = 32768;

// add_custom 算子 Tiling 参数。
// total elems:  x/y/z 各自元素总数 = N2 * N1。
// blockSize:    单核单次处理的元素数，须为 8 的倍数（half 对齐）。
// loopCount:    单核处理循环次数 = ceil(totalElems / blockSize / coreNum)。
// coreNum:     本次调用的 AI Core 核数。
// actualElems:  实际元素总数（用于尾部不足 blockSize 时的掩码）。
struct AddCustomTiling {
    uint32_t totalElems;
    uint32_t blockSize;
    uint32_t loopCount;
    uint32_t coreNum;
    uint32_t actualElems;
};

} // namespace op
} // namespace AscendC

#endif // ADD_CUSTOM_TILING_H_