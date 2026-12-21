/**
 * atanh_tiling.cpp —— atanh 算子 Host 侧 Tiling 实现
 *
 * 负责根据输入 Shape（4 维，如 [N4, N3, N2, N1]）计算元素总数，
 * 并按 256B 对齐拆分单核计算块，生成 AtanhTiling 参数。
 */
#include "atanh_tiling.h"

#include <cstring>
#include <iostream>

namespace atanh {

// 计算 4 维 Shape 对应的元素总数
static uint64_t CalcElementCount(const uint64_t *shape, uint32_t dimCount)
{
    uint64_t count = 1;
    for (uint32_t i = 0; i < dimCount; ++i) {
        count *= shape[i];
    }
    return count;
}

int32_t AtanhTilingFunc(const uint64_t *shape, uint32_t dimCount, AtanhTiling &tiling)
{
    if (shape == nullptr || dimCount != 4) {
        std::cerr << "[AtanhTiling] invalid shape: expect 4 dims, got " << dimCount << std::endl;
        return -1;
    }

    uint64_t total = CalcElementCount(shape, dimCount);
    if (total == 0) {
        std::cerr << "[AtanhTiling] empty input tensor" << std::endl;
        return -1;
    }

    // half（float16）每个元素 2 字节，256B 对齐 => 每块 128 个元素
    const uint32_t blockElements = ATANH_SINGLE_CORE_CALC_COUNT;
    uint32_t blockCount = static_cast<uint32_t>((total + blockElements - 1) / blockElements);

    std::memset(&tiling, 0, sizeof(tiling));
    tilting.total = static_cast<uint32_t>(total);
    tilting.blockCount = blockCount;
    tilting.calcCount = blockElements;

    return 0;
}

} // namespace atanh
