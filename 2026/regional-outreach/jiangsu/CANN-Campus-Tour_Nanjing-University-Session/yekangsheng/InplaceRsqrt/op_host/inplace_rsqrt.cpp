/*
 * @file  inplace_rsqrt.cpp
 * @brief InplaceRsqrt 原位算子 host 侧：算子注册、shape/dtype 推导与 tiling
 *
 * 功能：原位计算 y = 1/sqrt(x)，覆盖输入张量
 * 数据类型：float16；Format：ND；Shape：4 维 [N4, N3, N2, N1]
 */
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "inplace_rsqrt_tiling.h"

using namespace ge;

namespace ops {

constexpr uint32_t TENSOR_DIMS = 4;       // 固定 4 维
constexpr uint32_t ALIGN_NUM = 16;        // half 下 16 元素 = 32B，与 GM 32B 对齐匹配
constexpr uint32_t MAX_TILE_ELEMS = 8192; // 核内单次搬运/计算的最大元素数

/**
 * tiling 计算：
 *  - totalLength = N4*N3*N2*N1
 *  - 多核并行，每核 blockLength 元素（向上对齐到 16）
 *  - 核内按 tileLength 分块，配合 kernel 侧双缓冲流水
 */
static ge::graphStatus Tiling4InplaceRsqrt(gert::TilingContext *context)
{
    // 1. 取输入 shape，计算元素总数
    const gert::StorageShape *inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < inputShape->GetStorageShape().GetShapeNum(); ++i) {
        int64_t dim = inputShape->GetStorageShape().GetDim(i);
        OP_CHECK_IF(dim <= 0,
                    OP_LOGE("InplaceRsqrt", "invalid dim %lld at index %u", (long long)dim, i),
                    return ge::GRAPH_FAILED);
        totalLength *= static_cast<uint32_t>(dim);
    }

    // 2. 核数：尽量多核并行，每核至少处理 512 元素
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t totalCores = platform->GetCoreNumAiv();
    if (totalCores == 0) {
        totalCores = 1;
    }
    uint32_t usedCores = totalLength / 512 + ((totalLength % 512 != 0) ? 1 : 0);
    if (usedCores == 0) {
        usedCores = 1;
    }
    usedCores = usedCores < totalCores ? usedCores : totalCores;

    // 3. 分块：blockLength 向上对齐到 16（32B），tileLength 对齐且不超过 MAX_TILE_ELEMS
    uint32_t blockLength = (totalLength + usedCores - 1) / usedCores;
    blockLength = (blockLength + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
    if (blockLength == 0) {
        blockLength = ALIGN_NUM;
    }

    uint32_t tileLength = blockLength > MAX_TILE_ELEMS ? MAX_TILE_ELEMS : blockLength;
    tileLength = (tileLength + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
    uint32_t tileNum = (blockLength + tileLength - 1) / tileLength;

    // 4. 写入 TilingData
    TilingDataInplaceRsqrt tilingData;
    tilingData.totalLength = totalLength;
    tilingData.blockLength = blockLength;
    tilingData.tileLength = tileLength;
    tilingData.tileNum = tileNum;
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                            context->GetRawTilingData()->GetSize());
    context->GetRawTilingData()->SetDataSize(sizeof(tilingData));

    context->SetBlockDim(usedCores);
    context->SetTilingKey(0);  // 当前仅 float16 一种实现
    return ge::GRAPH_SUCCESS;
}

// shape 推导：输出与输入同 shape（原位覆盖）
static ge::graphStatus InferShape4InplaceRsqrt(gert::InferShapeContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_IF(inputShape->GetShapeNum() != TENSOR_DIMS,
                OP_LOGE("InplaceRsqrt", "shape must be 4-dim [N4,N3,N2,N1]"),
                return ge::GRAPH_FAILED);

    gert::Shape *outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    *outShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

// dtype 推导：仅支持 float16
static ge::graphStatus InferDataType4InplaceRsqrt(gert::InferDataTypeContext *context)
{
    ge::DataType inputDtype = context->GetInputDataType(0);
    OP_CHECK_IF(inputDtype != ge::DT_FLOAT16,
                OP_LOGE("InplaceRsqrt", "only float16 is supported, got dtype %d", static_cast<int32_t>(inputDtype)),
                return ge::GRAPH_FAILED);
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ops

namespace ops {
// 算子注册：单输入 self（float16/ND），单输出（原位语义，与 self 同内存）
class InplaceRsqrt : public OpDef {
public:
    explicit InplaceRsqrt(const char *name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
    }
};
OP_ADD(InplaceRsqrt);

// 注册 shape / dtype 推导与 tiling 函数
IMPL_OP(InplaceRsqrt)
    .InferShape(InferShape4InplaceRsqrt)
    .InferDataType(InferDataType4InplaceRsqrt)
    .Tiling(Tiling4InplaceRsqrt);
}  // namespace ops
