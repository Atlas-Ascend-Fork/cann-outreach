/**
 * @file add_custom_tiling.cpp
 * @brief AddCustom 算子 Tiling 计算实现
 *
 * 切分策略（逐元素算子，不涉及跨元素依赖，只需要把连续内存均匀分给各核）：
 *
 *   1. 选核数：按「每核至少 ADD_CUSTOM_MIN_ELEM_PER_CORE 个元素」估算需要的核数，
 *      数据量小时只用少量核，避免几十个核各搬几百字节、调度开销大于计算。
 *   2. 定每核长度：总长 / 核数 后向上取整到 32B（16 个 half）。这一步保证
 *      第 i 核的起始下标 i * blockLength 必为 16 的整数倍，于是 GM 地址天然 32B 对齐，
 *      Kernel 侧不需要再处理跨 block 的错位。
 *   3. 收敛核数：长度对齐后会变大，实际需要的核数可能少于第 1 步的结果，重算一次。
 *   4. 定单次搬运长度：不超过 ADD_CUSTOM_MAX_TILE_ELEM（UB 容量与流水粒度折中）。
 *
 * 举例：N2*N1 = 8192，平台 20 核
 *   第 1 步 needCore = ceil(8192 / 4096) = 2，第 2 步 perCore = 4096（已对齐），
 *   第 3 步 realCore = 2，第 4 步 tileLength = 4096，tileNum = 1 → 2 核各做 1 块。
 */

#include "add_custom_tiling.h"

namespace optiling {
namespace {
// 向上对齐到 align 的整数倍（align 取 2 的幂）
inline uint32_t AlignUp(uint32_t value, uint32_t align)
{
    return (value + align - 1) / align * align;
}
}  // namespace

bool CalcAddCustomTiling(uint64_t totalLength, uint32_t coreNum,
                         AddCustomTilingData &tilingData, uint32_t &blockDim)
{
    // 0) 入参检查：空张量无意义；规模上限留出对齐余量，避免下面的 +align-1 溢出
    if (totalLength == 0) {
        return false;
    }
    if (totalLength > static_cast<uint64_t>(UINT32_MAX - ADD_CUSTOM_ELEM_ALIGN)) {
        return false;
    }
    if (coreNum == 0) {
        coreNum = 1;
    }

    // 1) 估算需要的核数
    uint64_t needCore = (totalLength + ADD_CUSTOM_MIN_ELEM_PER_CORE - 1) / ADD_CUSTOM_MIN_ELEM_PER_CORE;
    if (needCore == 0) {
        needCore = 1;
    }
    if (needCore > coreNum) {
        needCore = coreNum;
    }

    // 2) 每核长度，向上对齐到 32B
    uint32_t perCore = static_cast<uint32_t>((totalLength + needCore - 1) / needCore);
    perCore = AlignUp(perCore, ADD_CUSTOM_ELEM_ALIGN);

    // 3) 对齐后重新收敛核数
    uint32_t realCore = static_cast<uint32_t>((totalLength + perCore - 1) / perCore);
    if (realCore == 0) {
        realCore = 1;
    }

    // 4) 单次搬运长度
    uint32_t tileLength = (perCore < ADD_CUSTOM_MAX_TILE_ELEM) ? perCore : ADD_CUSTOM_MAX_TILE_ELEM;
    tileLength = AlignUp(tileLength, ADD_CUSTOM_ELEM_ALIGN);

    // 5) 单核内循环次数（末核数据更少，Kernel 侧会在越界前提前结束循环）
    const uint32_t tileNum = (perCore + tileLength - 1) / tileLength;

    tilingData.totalLength = static_cast<uint32_t>(totalLength);
    tilingData.blockLength = perCore;
    tilingData.tileLength = tileLength;
    tilingData.tileNum = tileNum;
    blockDim = realCore;
    return true;
}

}  // namespace optiling
