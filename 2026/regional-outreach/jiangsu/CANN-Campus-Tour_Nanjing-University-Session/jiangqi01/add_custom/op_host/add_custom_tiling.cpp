/**
 * add_custom 算子 Tiling 计算
 *
 * 切分关系：
 *   blockLength = totalLength / numBlocks
 *   tileLength  = blockLength / tileNum / BUFFER_NUM
 *   loopCount   = tileNum * BUFFER_NUM
 * 必须满足 numBlocks * loopCount * tileLength == totalLength。
 *
 * 数据类型为 float16（half，2 字节），DataCopy 要求 32 字节对齐，
 * 因此 tileLength（元素数）必须是 16 的倍数。
 */
#include "add_custom_tiling.h"

#include <algorithm>

namespace {
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t BYTES_PER_ELEMENT = 2;                    // half
constexpr uint32_t ALIGN_ELEMENTS = 32 / BYTES_PER_ELEMENT;  // 16
}  // namespace

/**
 * 计算 TilingData
 * @param[in]  totalLength 元素总个数（N2 * N1）
 * @param[in]  numBlocks   AI Core 个数
 * @param[in]  tileNum     每个 AI Core 内的 tile 数量
 * @param[out] tiling      输出的切分参数
 * @return true 表示切分合法；false 表示参数无法整除，需调整
 */
bool ComputeAddCustomTiling(uint32_t totalLength, uint32_t numBlocks,
                            uint32_t tileNum, AddCustomTilingData& tiling) {
    if (totalLength == 0 || numBlocks == 0 || tileNum == 0) {
        return false;
    }
    if (totalLength % numBlocks != 0) {
        return false;
    }

    const uint32_t blockLength = totalLength / numBlocks;
    if ((blockLength / tileNum) % BUFFER_NUM != 0) {
        return false;
    }

    const uint32_t tileLength = blockLength / tileNum / BUFFER_NUM;
    if (tileLength == 0) {
        return false;
    }
    // 必须恰好覆盖整个 block，且满足 half 的 32B 对齐（16 个元素）
    // 若不满足，说明该 (numBlocks, tileNum) 组合非法，由调用方调整
    if (tileLength * tileNum * BUFFER_NUM != blockLength) {
        return false;
    }
    if (tileLength % ALIGN_ELEMENTS != 0) {
        return false;
    }

    tiling.totalLength = totalLength;
    tiling.numBlocks = numBlocks;
    tiling.blockLength = blockLength;
    tiling.tileNum = tileNum;
    tiling.tileLength = tileLength;
    return true;
}
