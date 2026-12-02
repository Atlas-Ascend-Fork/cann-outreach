/**
 * @file    add_custom_tiling.cpp
 * @brief   add_custom 算子 主机侧（CPU）tiling 计算实现
 *
 * 注意：主机侧 tiling 的“入口签名 + 注册方式”随 CANN 版本不同而不同，
 * 请以本机 CANN 的 AscendC 自定义算子 sample（如 add 算子）为准，
 * 将下方 AddCustomTiling 的分块计算逻辑套用进对应的入口函数即可。
 */
#include "add_custom_tiling.h"
#include "tiling_base.h"
#include <cstdint>

using namespace AscendC;

namespace optiling {

/**
 * @brief add_custom 主机侧 tiling 计算
 *
 * @param[in]  blockDim    算子启动的核心数
 * @param[in]  totalLen    输入张量总元素个数（= N2 * N1）
 * @param[out] tilingData  输出 tiling 数据
 */
void AddCustomTiling(uint32_t blockDim, uint32_t totalLen, TilingData *tilingData)
{
    auto *tiling = reinterpret_cast<AddCustomTilingData *>(tilingData);
    tiling->blockNum = 0;
    if (blockDim == 0 || totalLen == 0) {
        return;
    }

    // 分块数：每块最多 ADD_CUSTOM_BLOCK_ELEM 个元素，且不超过核心数
    int32_t blockNum = static_cast<int32_t>(
        (totalLen + ADD_CUSTOM_BLOCK_ELEM - 1) / ADD_CUSTOM_BLOCK_ELEM);
    if (blockNum > static_cast<int32_t>(blockDim)) {
        blockNum = static_cast<int32_t>(blockDim);
    }
    tiling->blockNum = blockNum;

    // 均匀切分，余数分给前 rem 块
    const uint32_t base = totalLen / static_cast<uint32_t>(blockNum);
    const uint32_t rem = totalLen % static_cast<uint32_t>(blockNum);
    uint32_t offset = 0;
    for (int32_t i = 0; i < blockNum; ++i) {
        const uint32_t len = base + ((i < static_cast<int32_t>(rem)) ? 1u : 0u);
        tiling->dataLen[i] = len;
        tiling->dataOffset[i] = offset;
        offset += len;
    }
}

}  // namespace optiling
