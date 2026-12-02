/*
 * gcd123 算子 Host 侧实现
 * 功能：计算两个输入（float16，4 维 ND，满足 Broadcast 关系）按元素求最大公约数，
 *       输出 Shape 为 self 与 other Broadcast 后的 Shape。
 */
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "platform/platform_info.h"
#include "gcd123_tiling.h"

using namespace ge;
using namespace std;

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    Gcd123TilingData tilingData;
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);

    // 计算输出各维大小（两个输入已校验满足 broadcast 关系）
    uint32_t totalLen = 1;
    for (size_t i = 0; i < 4; ++i) {
        uint32_t dSelf = selfShape->GetDim(i);
        uint32_t dOther = otherShape->GetDim(i);
        uint32_t dOut = dSelf > dOther ? dSelf : dOther;
        tilingData.set_dimOut(i, dOut);
        totalLen *= dOut;
    }
    tilingData.set_totalLen(totalLen);

    uint32_t selfNumel = selfShape->Size();
    uint32_t otherNumel = otherShape->Size();
    tilingData.set_selfNumel(selfNumel);
    tilingData.set_otherNumel(otherNumel);
    for (size_t i = 0; i < 4; ++i) {
        tilingData.set_dimSelf(i, selfShape->GetDim(i));
        tilingData.set_dimOther(i, otherShape->GetDim(i));
    }

    // 按 AI Core 数量切分输出元素
    auto platform = context->GetPlatformInfo();
    uint32_t coreNum = platform->GetCoreNumAiv();
    uint32_t perCoreNum = (totalLen + coreNum - 1) / coreNum;
    tilingData.set_perCoreNum(perCoreNum);

    context->SetBlockDim(coreNum);

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                            context->GetRawTilingData()->GetSize());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);

    // 校验 4 维并逐维检查 broadcast 关系
    for (size_t i = 0; i < 4; ++i) {
        uint32_t dSelf = selfShape->GetDim(i);
        uint32_t dOther = otherShape->GetDim(i);
        if (dSelf != dOther && dSelf != 1 && dOther != 1) {
            return ge::GRAPH_FAILED;
        }
    }

    gert::Shape outShape;
    outShape.SetDimNum(4);
    for (size_t i = 0; i < 4; ++i) {
        uint32_t dSelf = selfShape->GetDim(i);
        uint32_t dOther = otherShape->GetDim(i);
        outShape.SetDim(i, dSelf > dOther ? dSelf : dOther);
    }
    context->SetOutputShape(0, outShape);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

namespace ops {
class Gcd123Op : public OpDef {
public:
    Gcd123Op()
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(optiling::InferShapeFunc);
        this->SetInferDataType(optiling::InferDataTypeFunc);

        OpAICoreConfiguration aicoreConfig;
        aicoreConfig.dynamicCompileStaticFlag = {true};
        aicoreConfig.staticFlag = {true};
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .SetFlag("dynamicCompileStatic", "static")
            .AddConfig("ascend910b", aicoreConfig);

        OpAICoreConfiguration aicoreDynConfig;
        aicoreDynConfig.dynamicCompileStaticFlag = {true};
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .SetFlag("dynamicCompileStatic", "dynamic")
            .AddConfig("ascend910b", aicoreDynConfig);
    }
};

OP_ADD(Gcd123);
} // namespace ops
