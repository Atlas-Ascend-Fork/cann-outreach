/**
 * @file gcd123_tiling.cpp
 * @brief gcd123 算子 Tiling 计算
 *
 * 职责:
 *   1. 从框架填充的 TilingData 基类中读取 self / other 的 4 维 shape
 *   2. 推导 Broadcast 后的输出 shape（各维取 max）
 *   3. 计算两输入的各维步长（元素数），Broadcast 维步长记 0
 *   4. 将输出元素总数均匀切分到各 AI Core
 */
#include "gcd123_tiling.h"

#include <cstdint>

namespace optiling {

namespace {
constexpr uint32_t FP16_SIZE = 2;  // float16 字节数
}  // namespace

namespace {

/**
 * @brief 计算某输入张量的各维步长（单位: 元素个数）
 *        若输入在某一维上为 1 且输出该维大于 1，则该维为广播维，步长记 0
 * @param inDims    输入 shape
 * @param outDims   Broadcast 后的输出 shape
 * @param strideOut 输出步长数组（长度 GCD123_DIM_NUM）
 */
void CalcStride(const uint32_t inDims[], const uint32_t outDims[], int64_t strideOut[])
{
    // 从最后一维开始按连续内存布局计算
    int64_t suffix = 1;  // 该维之后各维的元素个数乘积
    for (int32_t i = static_cast<int32_t>(GCD123_DIM_NUM) - 1; i >= 0; --i) {
        if (inDims[i] == 1 && outDims[i] != 1) {
            strideOut[i] = 0;  // 广播维
        } else {
            strideOut[i] = suffix;
        }
        suffix *= static_cast<int64_t>(inDims[i]);
    }
}

}  // namespace

bool ComputeTilingGcd123(void *tilingee)
{
    if (tilingee == nullptr) {
        return false;
    }
    auto *tiling = static_cast<TilingGcd123 *>(tilingee);

    // ---------- 1. 读取框架填充的输入 shape 信息 ----------
    // 基类 TilingData 按算子定义顺序保存输入张量描述
    const uint32_t selfDimNum = tiling->self[0].dimNum;
    const uint32_t otherDimNum = tiling->other[0].dimNum;
    if (selfDimNum != GCD123_DIM_NUM || otherDimNum != GCD123_DIM_NUM) {
        return false;  // 仅支持 4 维 [N4, N3, N2, N1]
    }
    const uint32_t coreNum = tiling->coreNum;
    if (coreNum == 0) {
        return false;
    }

    uint32_t selfDims[GCD123_DIM_NUM] = {0};
    uint32_t otherDims[GCD123_DIM_NUM] = {0};
    for (uint32_t i = 0; i < GCD123_DIM_NUM; ++i) {
        selfDims[i] = tiling->self[0].dims[i];
        otherDims[i] = tiling->other[0].dims[i];
    }

    // ---------- 2. 推导 Broadcast 后的输出 shape ----------
    uint64_t totalCount = 1;
    for (uint32_t i = 0; i < GCD123_DIM_NUM; ++i) {
        // Broadcast 合法性: 某维相等，或其中一方为 1
        if (selfDims[i] != otherDims[i] && selfDims[i] != 1 && otherDims[i] != 1) {
            return false;
        }
        tiling->outShape[i] = (selfDims[i] > otherDims[i]) ? selfDims[i] : otherDims[i];
        totalCount *= tiling->outShape[i];
    }
    if (totalCount == 0) {
        return false;
    }
    tiling->outTotalCount = totalCount;

    // ---------- 3. 计算两输入的各维步长 ----------
    CalcStride(selfDims, tiling->outShape, tiling->selfStride);
    CalcStride(otherDims, tiling->outShape, tiling->otherStride);

    // ---------- 4. 多核切分 ----------
    // AI Core 数不超过输出元素总数（每核至少处理 1 个元素）
    uint32_t effCoreNum = coreNum;
    if (totalCount < static_cast<uint64_t>(effCoreNum)) {
        effCoreNum = static_cast<uint32_t>(totalCount);
    }
    tiling->blockNum = effCoreNum;
    tiling->perCoreCount = (totalCount + effCoreNum - 1) / effCoreNum;
    tiling->lastCoreCount = totalCount - static_cast<uint64_t>(effCoreNum - 1) * tiling->perCoreCount;

    (void)FP16_SIZE;  // 字节数换算在 Kernel 侧完成
    return true;
}

}  // namespace optiling
