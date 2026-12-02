/**
 * @file atanh_tiling.cpp
 * @brief Atanh算子的主机侧tiling文件
 *
 * tiling策略:
 *   ND格式4维张量无特殊排布, 直接按元素总数 N4*N3*N2*N1 展平为一维,
 *   再按固定长度 BLOCK_LEN(32个half, 等于AI Core向量计算宽度)划分为若干block,
 *   供AI Core逐块计算。
 */
#include "register/tiling_base.h"
#include "tiling/platform_info.h"
#include "tiling/tiling.h"
#include <vector>

using namespace AscendC::Tiling;

namespace {
// 单个block内的元素个数: half类型向量计算宽度为32 (32 x 16bit = 4 x 128bit)
const int32_t BLOCK_LEN = 32;
} // namespace

struct TilingData : public AscendC::Tiling::Base {
    uint32_t totalElementNum{0};   // 输入总元素数
    uint32_t blockLength{0};       // 每个block的元素个数
    uint32_t lastBlockLength{0};   // 最后一个block的元素个数
    uint32_t blockCount{0};        // block总数
};

void InitTiling(TilingData *tilingData, const uint32_t totalElementNum)
{
    tilingData->totalElementNum = totalElementNum;
    tilingData->blockLength = BLOCK_LEN;
    tilingData->lastBlockLength =
        (totalElementNum % BLOCK_LEN == 0) ? BLOCK_LEN : (totalElementNum % BLOCK_LEN);
    tilingData->blockCount = (totalElementNum + BLOCK_LEN - 1) / BLOCK_LEN;
}

namespace Optiling {
template <PlatformInfo::Platform Platform>
void AtanhOptiling(TilingData *tilingData, const AtanhOpTiling *opTiling)
{
    // shape为4维 [N4, N3, N2, N1], ND格式按元素总数展平处理
    uint32_t totalElementNum = 1;
    for (const auto &dim : opTiling->x.GetOriginShape()) {
        totalElementNum *= dim;
    }
    InitTiling(tilingData, totalElementNum);
}
} // namespace Optiling

void AtanhOptiling(TilingData *tilingData, const AtanhOpTiling *opTiling)
{
    Optiling::AtanhOptiling<PlatformInfo::PLATFORM_DEFAULT>(tilingData, opTiling);
}

REGISTER_TILING_DEFAULT_FUNCTION("Atanh", AtanhTilingKey);
