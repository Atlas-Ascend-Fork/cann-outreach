/**
 * @file atanh_custom.cpp
 * @brief atanh 自定义算子 Kernel 侧入口文件
 *
 * 入口参数顺序与算子原型声明顺序一致：
 * 输入 x、输出 y、workspace、tiling
 */

#include "atanh_custom.h"

using namespace ascendc;

extern "C" __global__ void atanh_custom(__gm__ half *x, __gm__ half *y, __gm__ void *workspace,
                                        __gm__ void *tiling)
{
    (void)workspace;

    const auto *tilingData = reinterpret_cast<const AtanhTilingData *>(tiling);
    const uint32_t totalElements = tilingData->totalElements;
    const uint32_t blockNum = tilingData->blockNum;
    const uint32_t numPerCore = tilingData->numPerCore;
    const uint32_t tailNum = tilingData->tailNum;
    const uint32_t tmpBufferSize = tilingData->tmpBufferSize;

    const uint32_t coreId = GetBlockIdx();
    // 本核数据段起始偏移与元素数（最后一个核处理尾部数据）
    const uint32_t offset = coreId * numPerCore;
    if (offset >= totalElements) {
        return;
    }
    const uint32_t count = (coreId == blockNum - 1) ? tailNum : numPerCore;

    AtanhCompute(x + offset, y + offset, count, tmpBufferSize);
}
