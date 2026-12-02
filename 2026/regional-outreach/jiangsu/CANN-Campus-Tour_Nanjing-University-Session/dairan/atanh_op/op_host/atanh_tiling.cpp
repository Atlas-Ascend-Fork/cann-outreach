/**
 * @file atanh_tiling.cpp
 * @brief atanh 算子 Host 侧 Tiling 计算实现
 *
 * 策略：将输入数据按 BLOCK_SIZE 个元素划分为若干 block，
 * 均分到各 AICore（每核连续负责 blockNum 个 block），
 * Kernel 侧按当前核号取块进行 CopyIn -> 向量计算 -> CopyOut。
 */
#include "atanh_tiling.h"

#include "tiling/platform.h"
#include "tiling/platform_ascendc.h"

using namespace tiling;
using namespace tilingplatform;

namespace ops {

Status AtanhTiling(const TilingContext *context)
{
    // 1. 获取输入元素总数（float16，2 字节/元素）
    const auto &inputs = context->GetInputs();
    uint32_t totalSize = inputs[0].GetTotalSizeBytes() / 2;

    // 2. 获取 AICore 数量
    uint32_t coreNum = GetPlatform()->GetAicoreCount();

    // 3. 计算 block 总数与每核 block 数（向上取整）
    uint32_t totalBlocks = (totalSize + optiling::BLOCK_SIZE - 1) / optiling::BLOCK_SIZE;
    uint32_t blockNum = 0;
    if (totalBlocks > 0 && coreNum > 0) {
        blockNum = (totalBlocks + coreNum - 1) / coreNum;
    }

    // 4. 分配并填充 TilingData
    auto *tilingData = context->AllocateTilingData<optiling::TilingData>(sizeof(optiling::TilingData));
    tilingData->coreNum = coreNum;
    tilingData->blockNum = blockNum;
    tilingData->totalSize = totalSize;
    tilingData->blockSize = optiling::BLOCK_SIZE;

    return Status::OK;
}

}  // namespace ops
