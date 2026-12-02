/**
 * @file    add_custom_tiling.cpp
 * @brief   add_custom 算子 tiling 函数（op_host，host 侧）
 */

#include "add_custom_tiling.h"

#include "register/tensor_register.h"

namespace {
/// 每块处理的元素数（half）：4096 * 2B = 8KB
constexpr uint64_t VECTOR_BLOCK_SIZE = 4096;
}  // namespace

/**
 * @brief add_custom 算子 tiling 函数
 *
 * 将 2D ND 张量按行主序展平为一维，按块划分到各 AICore：
 * 第 blockId 块由 (blockId % coreCount) 号 AICore 计算。
 *
 * @param tiling tiling 数据区（输出参数，由框架分配）
 * @param tensor 输入张量信息（输入参数）
 */
extern "C" __ge__ void AddCustomTilingFunc(GE::TilingData *tiling, GE::TensorRegister *tensor)
{
    AddCustomTiling *addCustomTiling = tiling->GetTilingData<AddCustomTiling>();

    uint32_t coreCount = tensor->GetBlockDim();
    if (coreCount == 0) {
        coreCount = 1;
    }

    // 取输入 x 的 2D 形状（图模式下 x、y、z 形状一致）
    GE::Tensor *x = tensor->GetTensorByIndex(0);
    const uint64_t shape0 = x->GetShapeDim(0);
    const uint64_t shape1 = x->GetShapeDim(1);
    const uint64_t totalLen = shape0 * shape1;

    addCustomTiling->totalLen = totalLen;
    addCustomTiling->blockSize = VECTOR_BLOCK_SIZE;
    addCustomTiling->totalBlocks = (totalLen + VECTOR_BLOCK_SIZE - 1) / VECTOR_BLOCK_SIZE;
    addCustomTiling->coreCount = coreCount;
}
