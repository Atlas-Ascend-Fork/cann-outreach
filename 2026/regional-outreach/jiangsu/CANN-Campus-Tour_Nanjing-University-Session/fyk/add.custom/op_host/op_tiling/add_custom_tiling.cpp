// ------------------------------------------------------------------------------
// add_custom 算子 Host 侧 Tiling 实现
//
// 职责:
//   1. 读取输入张量 x 的形状，计算总元素数 totalSize。
//   2. 依据本地缓冲(L1)容量上限，计算每个 block 可容纳的元素数 blockDim。
//   3. 把 totalSize 切分为 blockNum 个 block：
//        - 前 blockNum-1 个 block 大小为 blockDim
//        - 最后尾块大小为 tailDim (1 <= tailDim <= blockDim)
//   切分参数写入 AddCustomTilingData，供 Kernel 读取。
//
// 约束:
//   - float16，元素大小 2 字节。
//   - 向量单元对齐 32（half 精度一个向量 32 个元素）。
// ------------------------------------------------------------------------------

#include "add_custom_tiling.h"

#include <cstdint>

#include "tiling/platform/platform_ascendc.h"

namespace ge {

// 本地缓冲(L1)使用上限（字节）。留有余量，避免挤占其他系统缓冲。
static constexpr uint32_t MAX_LOCAL_SIZE = 128 * 1024;
// float16 元素字节数
static constexpr uint32_t DTYPE_SIZE = 2;
// 需要同时驻留 L1 的缓冲个数：x、y、z 各一份
static constexpr uint32_t BUF_COUNT = 3;
// 向量对齐粒度（half 精度一个向量 32 个元素）
static constexpr uint32_t ALIGN = 32;

__ge__ TilingBase* AddCustomTiling(uint32_t workspace, TilingData* tilingData, const TContext* context) {
    (void)workspace;
    (void)context;

    // 1) 获取输入张量 x 的原始形状
    const TensorDesc* xDesc = tilingData->GetInputDesc(0);
    if (xDesc == nullptr) {
        return nullptr;
    }

    auto xShape = xDesc->GetOriginShape();
    uint64_t totalSize = 1;
    for (uint32_t i = 0; i < xShape.size(); ++i) {
        totalSize *= xShape[i];
    }

    // 2) 依据 L1 容量上限计算单个 block 可容纳的元素数（对齐到 32）
    uint32_t maxBlockDim = MAX_LOCAL_SIZE / (DTYPE_SIZE * BUF_COUNT);
    maxBlockDim = (maxBlockDim / ALIGN) * ALIGN;
    if (maxBlockDim < ALIGN) {
        maxBlockDim = ALIGN;
    }

    // 3) 切分：前 blockNum-1 个 block 为 blockDim，最后尾块为 tailDim
    AddCustomTilingData* tiling = tilingData->GetTiling<AddCustomTilingData>();
    tiling->totalSize = static_cast<uint32_t>(totalSize);
    tiling->blockDim  = maxBlockDim;
    tiling->blockNum  = (static_cast<uint32_t>(totalSize) + maxBlockDim - 1) / maxBlockDim;
    tiling->tailDim   = static_cast<uint32_t>(totalSize) - (tiling->blockNum - 1) * maxBlockDim;

    return tiling;
}

} // namespace ge
