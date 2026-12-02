/**
 * @file  add_custom_tiling.cpp
 * @brief add_custom 算子 Host 侧 Tiling 计算实现。
 *
 * Tiling 目标：
 *   1. 把二维 Shape [N2, N1] 视为一段连续内存（ND 格式、行优先），按元素总数切核；
 *   2. 每个 AI Core 负责长度基本一致的连续区间，区间起点按对齐粒度对齐，
 *      使整 tile 在 GM 侧天然 32B 对齐；最后一核承担余量；
 *   3. 单核内再按 tileLength 切 tile，tileLength 上限由 UB 预算推导（见头文件）；
 *   4. 所有长度按 ADD_CUSTOM_ALIGN_ELEM_NUM（16 元素 / 32B）对齐，避免非对齐搬运。
 */

#include "add_custom_tiling.h"

#include <cstring>

namespace {

/** @brief a / b 向上取整（b 非 0）。 */
inline uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

}  // namespace

uint32_t ComputeAddCustomTiling(uint32_t rawLength, uint32_t coreNumHint, AddCustomTilingData* tiling)
{
    if (tiling == nullptr) {
        return 0;
    }
    std::memset(tiling, 0, sizeof(AddCustomTilingData));

    if (rawLength == 0) {
        return 0;
    }

    const uint32_t totalLength = AlignUpElem(rawLength);

    // ---- 1. 确定启用的 AI Core 数 -------------------------------------------
    // 可用核数以 Host 侧探测结果为上限，同时保证"每核至少 MIN_ELEM_PER_CORE 个元素"，
    // 避免小 Shape 场景下启动大量空转核。
    uint32_t coreLimit = (coreNumHint == 0) ? ADD_CUSTOM_MAX_AI_CORE_NUM : coreNumHint;
    if (coreLimit > ADD_CUSTOM_MAX_AI_CORE_NUM) {
        coreLimit = ADD_CUSTOM_MAX_AI_CORE_NUM;
    }
    uint32_t coreNum = CeilDiv(totalLength, ADD_CUSTOM_MIN_ELEM_PER_CORE);
    if (coreNum == 0) {
        coreNum = 1;
    }
    if (coreNum > coreLimit) {
        coreNum = coreLimit;
    }

    // ---- 2. 每核处理长度 ----------------------------------------------------
    // 向上取整切分后，再按对齐粒度向上对齐。这样除最后一核的尾 tile 外，
    // 所有 tile 的 GM 起始偏移都是 32B 对齐的，Kernel 侧可以走对齐 DataCopy 快路径；
    // 最后一核的实际长度由 Kernel 侧按 totalLength 截断，天然支持余量。
    const uint32_t blockLength = AlignUpElem(CeilDiv(totalLength, coreNum));

    // ---- 3. 单 tile 长度 ----------------------------------------------------
    // tileLength 取 min(UB 预算推导的上限, 单核长度)；blockLength 已对齐，直接向下对齐即可。
    uint32_t tileLength = ADD_CUSTOM_MAX_TILE_ELEM_NUM;
    if (tileLength > blockLength) {
        tileLength = blockLength;
    }

    tiling->totalLength = totalLength;
    tiling->blockLength = blockLength;
    tiling->tileLength = tileLength;
    tiling->tileNum = CeilDiv(blockLength, tileLength);
    tiling->coreNum = coreNum;
    tiling->alignElemNum = ADD_CUSTOM_ALIGN_ELEM_NUM;

    return coreNum;
}
