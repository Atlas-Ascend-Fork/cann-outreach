#include "inplace_rsqrt_tiling.h"

#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 元素总数：输入为 4 维 [N4, N3, N2, N1] 的 ND 张量
    const gert::Shape& inputShape = context->GetInputShape(0)->GetStorageShape();
    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < inputShape.GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(inputShape.GetDim(i));
    }

    // 每次向量化搬运/计算的元素个数（8192 * sizeof(half) = 16KB UB buffer）
    uint32_t tileNum = 8192;

    // 多核并行：按 AI Vector 核数切分数据
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t coreNum = platform->GetCoreNumAiv();
    uint32_t blockDim = (coreNum == 0) ? 1 : coreNum;
    if (blockDim > totalLength) {
        blockDim = totalLength;
    }

    InplaceRsqrtTilingData tilingData;
    tilingData.set_totalLength(totalLength);
    tilingData.set_tileNum(tileNum);
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                            context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    context->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {
// Shape 推导：原位算子，输出形状与输入相同
static ge::graphStatus InferShapeFunc(gert::InferShapeContext* context)
{
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    return ge::GRAPH_SUCCESS;
}

class InplaceRsqrt : public OpDef {
public:
    explicit InplaceRsqrt()
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShapeFunc(InferShapeFunc);
        this->AICore().SetTiling(optiling::TilingFunc);
    }
};
OP_ADD(InplaceRsqrt);
}  // namespace ops
