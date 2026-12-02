/**
 * @file relu_tiling.cpp
 * @brief Relu 算子 Host 侧 Tiling 计算实现。
 *
 * 切分策略（总思路：多核均分 -> 32B 对齐 -> 核内再切 tile）：
 *   1. 由 4 维 shape 计算元素总数 totalLength；
 *   2. 按可用核数均分得到每核元素数 numPerCore，并向上对齐到 32B（16 个 float16 元素），
 *      保证除最后一个核外，每个核的搬运长度都满足对齐要求；
 *   3. 根据 numPerCore 反推实际需要的核数，避免出现空核；
 *   4. 核内按 kTileNumPerCore 均分后再对齐，并限制在 UB 容量允许的 tile 上限内。
 */
#include "relu_tiling.h"

namespace relu {
namespace {
constexpr uint32_t kShapeDimNum = 4U;

inline uint64_t DivCeil(uint64_t value, uint64_t divisor)
{
    return (value + divisor - 1U) / divisor;
}

inline uint64_t AlignUp(uint64_t value, uint64_t align)
{
    return DivCeil(value, align) * align;
}
}  // namespace

bool ComputeReluTiling(const uint64_t shape[4], uint32_t blockNum, ReluTilingData &tiling)
{
    if (shape == nullptr) {
        return false;
    }

    // 1. 计算元素总数，并做溢出检查
    uint64_t totalLength = 1U;
    for (uint32_t i = 0U; i < kShapeDimNum; ++i) {
        if (shape[i] == 0U) {
            return false;
        }
        if (totalLength > kMaxTotalLength / shape[i]) {
            return false;
        }
        totalLength *= shape[i];
    }
    if (totalLength == 0U || totalLength > kMaxTotalLength) {
        return false;
    }

    // 2. 校验并归一化核数
    uint32_t validBlockNum = (blockNum == 0U) ? kDefaultBlockNum : blockNum;
    if (validBlockNum > kMaxBlockNum) {
        validBlockNum = kMaxBlockNum;
    }
    if (static_cast<uint64_t>(validBlockNum) > totalLength) {
        validBlockNum = static_cast<uint32_t>(totalLength);
    }
    if (validBlockNum == 0U) {
        return false;
    }

    // 3. 每核元素数：均分后向上对齐到 32B
    const uint64_t numPerCore = AlignUp(DivCeil(totalLength, validBlockNum), kAlignElements);
    if (numPerCore == 0U || numPerCore > kMaxTotalLength) {
        return false;
    }

    // 4. 反推实际需要的核数，去掉尾部空核
    const uint32_t realBlockNum = static_cast<uint32_t>(DivCeil(totalLength, numPerCore));
    if (realBlockNum == 0U || realBlockNum > validBlockNum) {
        return false;
    }

    // 5. 核内 tile 长度：按 kTileNumPerCore 均分 -> 32B 对齐 -> 限制上限
    uint64_t tileLength = AlignUp(DivCeil(numPerCore, kTileNumPerCore), kAlignElements);
    if (tileLength > kMaxTileElements) {
        tileLength = kMaxTileElements;
    }
    if (tileLength == 0U) {
        tileLength = kAlignElements;
    }

    tiling.totalLength = totalLength;
    tiling.blockNum = realBlockNum;
    tiling.numPerCore = static_cast<uint32_t>(numPerCore);
    tiling.tileLength = static_cast<uint32_t>(tileLength);
    tiling.tailNumLastCore =
        static_cast<uint32_t>(totalLength - numPerCore * static_cast<uint64_t>(realBlockNum - 1U));
    return true;
}

}  // namespace relu
