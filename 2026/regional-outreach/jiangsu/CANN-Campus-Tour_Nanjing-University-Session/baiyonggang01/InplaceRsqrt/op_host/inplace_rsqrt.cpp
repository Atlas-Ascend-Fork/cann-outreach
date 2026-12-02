/*
 * InplaceRsqrt 算子 Host 侧实现
 * 功能: 原位计算 out = 1 / sqrt(self)，并覆盖输入张量 self 的内存
 * 数据类型: float16 (half)，数据格式: ND，Shape 4 维 [N4, N3, N2, N1]
 * 输入: self —— 待求倒数平方根的张量（原位覆盖）
 * 输出: self —— 原位输出（与输入共享内存）
 */
#include "inplace_rsqrt_tiling.h"
#include "register/op_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace ops {

constexpr uint32_t TILING_NUM = 1;
constexpr uint32_t MIN_PER_CORE = 128;     // 每核最少分到的元素数，避免核数过多导致小分片
constexpr uint32_t TILE_LENGTH_MAX = 8192; // 单个分块的最大元素个数（UB 容量约束）

// 4 维 Shape 校验: [N4, N3, N2, N1]，各维度 >= 0
static ge::graphStatus CheckShape(const gert::Shape &shape)
{
    if (shape.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 形状推导: 原位算子，输出 shape 与输入 self 一致
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    if (selfShape == nullptr || CheckShape(*selfShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *outShape = context->GetOutputShape(0);
    if (outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outShape = *selfShape;
    return ge::GRAPH_SUCCESS;
}

// 数据类型推导: 输出与输入一致，均为 float16
static ge::graphStatus InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    ge::DataType selfDtype = context->GetInputDataType(0);
    if (selfDtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, selfDtype);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    if (selfShape == nullptr || CheckShape(*selfShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalNum = static_cast<uint32_t>(selfShape->GetShapeSize());

    // 获取 AI Core 可用核数
    auto platformInfo = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t coreNum = platformInfo->GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }

    // 计算 blockDim: 数据量小时减少使用核数，保证每核至少 MIN_PER_CORE 个元素
    uint32_t perCoreNum = (totalNum + coreNum - 1) / coreNum;
    uint32_t blockDim = (perCoreNum < MIN_PER_CORE) ? ((totalNum + MIN_PER_CORE - 1) / MIN_PER_CORE) : coreNum;
    if (blockDim == 0) {
        blockDim = 1;
    }
    uint32_t blockLength = (totalNum + blockDim - 1) / blockDim;

    // 核内分块
    uint32_t tileNum = (blockLength + TILE_LENGTH_MAX - 1) / TILE_LENGTH_MAX;
    uint32_t tileLength = (tileNum > 1) ? TILE_LENGTH_MAX : blockLength;
    uint32_t lastTileLength = blockLength - (tileNum - 1) * tileLength;

    InplaceRsqrtTilingData *tilingData = context->GetTilingData<InplaceRsqrtTilingData>();
    if (tilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData->totalNum = totalNum;
    tilingData->blockLength = blockLength;
    tilingData->tileNum = tileNum;
    tilingData->tileLength = tileLength;
    tilingData->lastTileLength = lastTileLength;

    context->SetBlockDim(blockDim);
    context->SetTilingKey(TILING_NUM);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(InplaceRsqrt)
    .InferShape(InferShapeFunc)
    .InferDataType(InferDataTypeFunc)
    .Tiling(TilingFunc);

} // namespace ops
