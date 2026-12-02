/**
 * atanh operator - host side:
 *   - Tiling implementation (TilingFunc)
 *   - shape / data type inference
 *   - OpDef registration (input/output: float16, Format = ND)
 */
#include "atanh_tiling.h"

#include <vector>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

static constexpr uint32_t TYPE_SIZE = 2;  // float16 = 2 bytes
static constexpr uint32_t VECTOR_ELEMENT_NUM = 32;  // 256-bit vector unit holds 32 float16 elements

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    AtanhTilingData tiling;

    // 1) total element count. Input is 4-D [N4,N3,N2,N1] in ND format (contiguous),
    //    the elementwise kernel processes it as one flat array.
    const gert::Shape* xShape = context->GetInputShape(0);
    uint32_t totalLength = static_cast<uint32_t>(xShape->GetOriginShape().GetShapeSize());

    // 2) platform info: AI core number and Unified Buffer size
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t coreNum = ascendcPlatform->GetCoreNum();
    uint64_t ubSize = 0;
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    // 3) even split across AI cores; the last core takes the remainder
    uint32_t blockLength = (totalLength == 0) ? 0 : (totalLength + coreNum - 1) / coreNum;
    context->SetBlockDim(coreNum);

    // 4) temp space required by the AscendC::Atanh advanced API (host-side interface).
    //    NOTE: on newer CANN versions the first parameter type is AscendC::TensorShape;
    //    adjust the construction accordingly if compilation fails.
    std::vector<int64_t> srcDims;
    int32_t dimNum = xShape->GetOriginShape().GetDimNum();
    for (int32_t i = 0; i < dimNum; ++i) {
        srcDims.push_back(xShape->GetOriginShape().GetDim(i));
    }
    ge::Shape srcShape(srcDims);
    uint32_t tmpMax = 0, tmpMin = 0;
    AscendC::GetAtanhMaxMinTmpSize(srcShape, TYPE_SIZE, false, tmpMax, tmpMin);
    // reserve min(max, available UB); never below min for correctness
    uint32_t tmpSize = (ubSize >= static_cast<uint64_t>(tmpMax)) ? tmpMax : static_cast<uint32_t>(ubSize);
    if (tmpSize < tmpMin) {
        tmpSize = static_cast<uint32_t>(ubSize);
    }
    if (tmpSize == 0) {
        tmpSize = 32;  // keep a non-zero buffer so AllocTensor stays valid
    }

    // 5) tile length: the remaining UB is shared by the in/out queues (2 in + 2 out buffers)
    uint64_t remainUb = ubSize - tmpSize;
    uint32_t tileLength = static_cast<uint32_t>(remainUb / (4 * TYPE_SIZE));
    tileLength = (tileLength / VECTOR_ELEMENT_NUM) * VECTOR_ELEMENT_NUM;  // align to 32 float16
    if (tileLength < VECTOR_ELEMENT_NUM) {
        tileLength = VECTOR_ELEMENT_NUM;
    }
    if (blockLength > 0 && tileLength > blockLength) {
        tileLength = blockLength;
    }
    if (tileLength == 0) {
        tileLength = 1;
    }

    tiling.set_totalLength(totalLength);
    tiling.set_blockLength(blockLength);
    tiling.set_tileLength(tileLength);
    tiling.set_tmpBufferSize(tmpSize);

    // serialize and save into the tiling context
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // no workspace is used
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

// output shape = input shape
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    gert::Shape* outputShape = context->GetOutputShape(0);
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

// output data type = input data type (float16)
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class Atanh : public OpDef {
public:
    explicit Atanh(const char* name) : OpDef(name)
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

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(Atanh);

}  // namespace ops
