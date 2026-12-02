/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子 Host 侧实现:
 *        1. 输出 Shape / 数据类型推断 (逐元素运算, 输出与输入 x 一致);
 *        2. Tiling 计算 (将 2 维张量的总元素数划分为固定元素数的数据块)。
 *
 * 本文件与 tiling_key.h 中的 TilingData 结构体共同构成 Host 侧 tiling 库
 * (libadd_custom_tiling.so), 由 opdef (op_def/add_custom.json) 引用。
 */
#include "tiling_key.h"

#include <cstddef>
#include <cstdint>

#include "register/op_def.h"
#include "register/op_def_common.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_base.h"
#include "tiling/tiling_data_base.h"
#include "tiling/types.h"

namespace {

/// 每个数据块的最大元素个数 (float16 下为 64KB, 满足 910 系列芯片 UB 容量)
constexpr uint32_t BLOCK_SIZE = 32768;

}  // namespace

/**
 * @brief 输出 Shape 推断: 逐元素运算, 输出 shape 与输入 x 完全一致
 *
 * @param[in, out] inferData shape 推断数据
 * @return Status 推断结果
 */
Status AddCustomInferShape(SingleInferShapeData &inferData)
{
    const TensorShape &inputShape = inferData.GetInputShape(0);
    TensorShape outputShape(inputShape);
    return inferData.SetOutputShape(0, outputShape);
}

/**
 * @brief 输出数据类型推断: 输出 dtype 与输入 x 一致 (float16)
 *
 * @param[in, out] inferData dtype 推断数据
 * @return Status 推断结果
 */
Status AddCustomInferDtype(SingleInferDtypeData &inferData)
{
    const DTType &inputDtype = inferData.GetInputDtype(0);
    return inferData.SetOutputDtype(0, inputDtype);
}

/**
 * @brief Tiling 计算入口 (opdef tiling_func = TilingAddCustom)
 *
 * 将 2 维张量 [N2, N1] 的总元素数 N2 * N1 划分为若干数据块:
 *   curBlockDimCount = BLOCK_SIZE
 *   totalBlockCnt    = ceil(totalDimCount / BLOCK_SIZE)
 *   curBlockOffset   = 0 (本示例按单核顺序处理全部数据块)
 *
 * @param[in]  opDesc     算子描述 (含输入张量 shape 等)
 * @param[out] tilingData tiling 数据输出
 */
void TilingAddCustom(const OpDesc &opDesc, TilingData *tilingData)
{
    if (tilingData == nullptr) {
        return;
    }

    // 输入 x 的总元素数 (2 维 [N2, N1] -> N2 * N1)
    const TensorShape &inputShape = opDesc.GetInputShape(0);
    uint64_t totalDimCount = 1;
    for (uint32_t i = 0; i < inputShape.GetDimNum(); i++) {
        totalDimCount *= static_cast<uint64_t>(inputShape.GetDim(i));
    }

    tilingData->curBlockDimCount = BLOCK_SIZE;
    tilingData->totalBlockCnt = static_cast<uint32_t>((totalDimCount + BLOCK_SIZE - 1) / BLOCK_SIZE);
    tilingData->curBlockOffset = 0;
}
