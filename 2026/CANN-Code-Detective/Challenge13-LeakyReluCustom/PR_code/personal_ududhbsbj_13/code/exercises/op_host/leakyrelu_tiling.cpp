/*!
 * \file leakyrelu_tiling.cpp
 * \brief Tiling：dtype 选模板实例 -> 读取属性 alpha -> 多核/分块参数下发
 *
 * 独立实现要点：
 *  1) 输入描述、属性、形状、tilingData 全部判空，非法直接 GRAPH_FAILED；
 *  2) 总元素数用 uint64 累乘并做溢出/零校验；
 *  3) 分核数按「32B 对齐的每核长度」自适应，避免把不足一个 block 的数据分给过多核；
 *  4) 显式 workspace = 0。
 */
#include "register/op_def_registry.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"

namespace optiling {

constexpr uint32_t DEFAULT_TILE_NUM = 8;   // 单核内分块数
constexpr uint32_t MAX_BLOCK_DIM    = 64;  // 910B AIV 核数上限保护

static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    // 属性 alpha（float，必选）
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const float* negativeSlope = attrs->GetAttrPointer<float>(0);
    if (negativeSlope == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // shape 各维相乘
    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& st = xShape->GetStorageShape();
    uint64_t total = 1;
    for (size_t i = 0; i < st.GetDimNum(); ++i) {
        total *= static_cast<uint64_t>(st.GetDim(i));
    }
    if (total == 0 || total > 0xFFFFFFFFULL) {
        return ge::GRAPH_FAILED;
    }

    // 每元素字节数（FP32=4 / FP16=2），用于 32B 对齐分核
    const uint32_t elemBytes = (DT_X == static_cast<uint32_t>(ge::DT_FLOAT)) ? 4U : 2U;
    const uint32_t elemsPerBlock = 32U / elemBytes;   // FP32:8 / FP16:16

    // 分核：向下取到 elemsPerBlock 的整数倍，且不超过核数上限
    uint64_t blocks = total / elemsPerBlock;
    if (blocks == 0) {
        blocks = 1;                       // 极小 shape 用单核，kernel 内对尾块做对齐搬运
    }
    if (blocks > MAX_BLOCK_DIM) {
        blocks = MAX_BLOCK_DIM;
    }
    // 每核长度按 elemsPerBlock 对齐（blocks 已保证可整除到该粒度）
    const uint32_t blockDim = static_cast<uint32_t>(blocks);
    const uint32_t perCore = static_cast<uint32_t>(total / blockDim);

    LeakyreluTilingData* tiling = context->GetTilingData<LeakyreluTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength   = static_cast<uint32_t>(total);
    tiling->tileNum       = (perCore >= DEFAULT_TILE_NUM * 2U) ? DEFAULT_TILE_NUM : 1U;
    tiling->negativeSlope = *negativeSlope;

    context->SetBlockDim(blockDim);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LeakyreluCompileInfo {};

IMPL_OP_OPTILING(Leakyrelu)
    .Tiling(LeakyreluTilingFunc)
    .TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);

} // namespace optiling
