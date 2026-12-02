#include <vector>
#include <numeric>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "relu_tiling.h"

using namespace ge;
using namespace AscendC;

namespace ops {

// shape 推导：单输入单输出，输出 shape 与输入完全一致（支持任意 4 维 [N4,N3,N2,N1]）
static graphStatus InferShapeRelu(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return GRAPH_FAILED;
    }
    *yShape = *xShape;
    return GRAPH_SUCCESS;
}

// dtype 推导：float16 -> float16
static graphStatus InferDtypeRelu(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}

static graphStatus TilingFunc(gert::TilingContext* context)
{
    ReLUTiling tiling;

    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();

    auto platformInfo = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t blockDim = platformInfo->GetCoreNumAiv();
    // 元素数少于核数时避免空核
    blockDim = totalLength < blockDim ? (totalLength == 0 ? 1 : totalLength) : blockDim;

    // 每个分片 4096 个 fp16（8KB），双 buffer 下 UB 占用约 32KB
    uint32_t tileLength = 4096;

    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(tileLength);
    tiling.set_blockDim(blockDim);

    context->SetBlockDim(blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return GRAPH_SUCCESS;
}

class ReLuCustom : public OpDef {
public:
    explicit ReLuCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(InferShapeRelu)
            .SetInferDataType(InferDtypeRelu)
            .SetTiling(TilingFunc);
    }
};

OP_ADD(ReLuCustom);

} // namespace ops
