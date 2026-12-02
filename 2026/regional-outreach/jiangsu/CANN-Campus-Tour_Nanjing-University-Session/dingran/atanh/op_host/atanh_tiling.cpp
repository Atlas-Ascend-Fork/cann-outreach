/*!
 * \file atanh_tiling.cpp
 * \brief atanh 算子 Tiling 实现
 *
 * tiling 数据传递三个标量：
 *   - totalLength ：输入张量总元素数（4 维 shape 各维相乘）
 *   - blockLength ：每核基准长度（向上取整到 16 元素倍数，
 *                   保证 half 下每核 GM 起始地址 32 字节对齐）
 *   - tileLength  ：核内单 tile 元素数（固定 1024）
 * 多核切分（总长截断）与核内分块、尾块处理均在 kernel 内完成，
 * 因此任意形状（含非对齐形状）都能被完整、正确地处理。
 */

#include "register/op_def_registry.h"

#include "../op_kernel/atanh_tiling_data.h"
#include "../op_kernel/atanh_tiling_key.h"

namespace optiling {

// 核内单 tile 元素数：half 下每 tile 2KB；双缓冲 x/y（half）+
// 3 个 float32 中间 buffer，每 tile 合计 UB 占用 16KB，
// 远小于 910B 单核 UB 容量
const uint32_t TILE_LENGTH = 1024;
// 启动的 AIV 核数（kernel 侧用 GetBlockIdx/GetBlockNum 自适应切分）
const uint32_t BLOCK_DIM = 8;
// half 32 字节对齐 = 16 个元素，用于对齐每核起始地址
const uint32_t ALIGN_ELEMS = 16;

static ge::graphStatus AtanhTilingFunc(gert::TilingContext* context)
{
    // 获取输入 dtype，按模板参数选择 tilingKey（本算子仅 float16 一个实例）
    auto inputDesc = context->GetInputDesc(0);
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    // 输入 shape 逐维相乘得到总元素数（ND 连续存储，逐元素算子只需总长度）
    AtanhTilingData* tiling = context->GetTilingData<AtanhTilingData>();
    const gert::StorageShape* xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(xShape->GetStorageShape().GetDim(i));
    }

    // 每核基准长度：先向上取整，再对齐到 16 元素倍数（32B），
    // 保证每核 GM 起始地址 32 字节对齐（DataCopy 对齐约束）；
    // totalLength 不能被 blockLength 整除时，最后一个核处理剩余部分
    uint32_t blockLength = 0;
    if (totalLength > 0) {
        blockLength = (totalLength + BLOCK_DIM - 1) / BLOCK_DIM;
        blockLength = ((blockLength + ALIGN_ELEMS - 1) / ALIGN_ELEMS) * ALIGN_ELEMS;
    }

    tiling->totalLength = totalLength;
    tiling->blockLength = blockLength;
    tiling->tileLength = TILE_LENGTH;

    // 配置启动核数
    context->SetBlockDim(BLOCK_DIM);

    // 配置 workspace 大小（本算子无需 workspace）
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAtanh([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AtanhCompileInfo {};

IMPL_OP_OPTILING(Atanh).Tiling(AtanhTilingFunc).TilingParse<AtanhCompileInfo>(TilingParseForAtanh);

} // namespace optiling
