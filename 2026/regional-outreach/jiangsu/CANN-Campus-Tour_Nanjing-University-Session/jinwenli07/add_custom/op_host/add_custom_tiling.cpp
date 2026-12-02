/**
 * @file    add_custom_tiling.cpp
 * @brief   add_custom 算子 Host 侧 tiling 实现
 *
 * 职责：
 *   - 读取输入张量 Shape，计算总元素数
 *   - 按 BLOCK_LEN 分块，填充 AddCustomTiling 结构体
 *
 * tiling 计算与具体硬件无关，纯 CPU 计算。
 */
#include "add_custom_tiling.h"

#include "register/op_def_registry.h"

namespace optiling {

/**
 * @brief 核心 tiling 计算：将一维连续数据切分为若干 BLOCK_LEN 大小的块
 *
 * @param totalSize  张量总元素个数
 * @param tiling     输出 tiling 结构体
 */
void AddCustomTilingCalc(const uint32_t totalSize, AddCustomTiling *tiling)
{
    tiling->originalDataSize = totalSize;

    // 空张量：0 块
    if (totalSize == 0) {
        tiling->blockNum = 0;
        tiling->blockLen = 0;
        tiling->tailLen = 0;
        return;
    }

    tiling->blockLen = BLOCK_LEN;
    tiling->blockNum = (totalSize + BLOCK_LEN - 1) / BLOCK_LEN;  // 向上取整
    // 末块：若能整除则末块也是满块，否则为余数
    const uint32_t remainder = totalSize % BLOCK_LEN;
    tiling->tailLen = (remainder == 0) ? BLOCK_LEN : remainder;
}

}  // namespace optiling

namespace ge {

/**
 * @brief add_custom 算子的 tiling 入口函数（由框架在 host 侧调用）
 */
bool AddCustomTilingFunc(const ge::HostContext &hostContext,
                         ge::TilingContext &tilingContext)
{
    // 1. 读取输入 x 的 Shape（输入 0）
    const ge::Shape &xShape = hostContext.GetInputShape(0);

    // 2. 计算总元素数（2 维 [N2, N1] -> N2 * N1）
    uint32_t totalSize = 1;
    const uint32_t dimNum = xShape.GetDimNum();
    for (uint32_t i = 0; i < dimNum; ++i) {
        totalSize *= static_cast<uint32_t>(xShape.GetDim(i));
    }

    // 3. 获取并填充 tiling 数据
    optiling::AddCustomTiling *tiling =
        tilingContext.GetTilingData<optiling::AddCustomTiling>();
    optiling::AddCustomTilingCalc(totalSize, tiling);

    return true;
}

}  // namespace ge
