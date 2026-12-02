/*
 * add_custom 算子 Host 侧实现
 * 功能：z = x + y，逐元素加法
 * Shape: [N2, N1]（2 维），dtype: float16，format: ND
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform.h"

using namespace ge;

namespace optiling {

constexpr uint32_t TILE_NUM = 8; // 计算循环切分份数

static ge::graphStatus AddCustomTilingFunc(gert::TilingContext *context)
{
    auto shapeX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeX);

    uint32_t totalLength = 1;
    for (size_t i = 0; i < shapeX->GetStorageShape().GetDimNum(); i++) {
        totalLength *= shapeX->GetStorageShape().GetDim(i);
    }

    // 依据 NPU 核内 UB 容量计算每次处理的元素数（float16 占 2 字节）
    auto platformInfo = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t ubSize = platformInfo->GetCoreAivNum() > 0 ? 248 * 1024 : 248 * 1024;
    uint32_t tileLength = totalLength / TILE_NUM;
    tileLength = tileLength < 1 ? 1 : tileLength;

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(tileLength);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());

    context->SetBlockDim(1);
    context->SetTilingKey(0);
    (void)ubSize; // 预留：如需按 UB 容量细化切分可使用
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus AddCustomInferShapeFunc(gert::InferShapeContext *context)
{
    auto shapeX = context->GetInputShape(0);
    auto shapeY = context->GetInputShape(1);
    auto shapeZ = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeX);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeY);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeZ);

    // 逐元素加法要求 x、y 同形，输出与输入同形
    shapeZ->SetDimNum(shapeX->GetDimNum());
    for (size_t i = 0; i < shapeX->GetDimNum(); i++) {
        if (shapeX->GetDim(i) != shapeY->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
        shapeZ->SetDim(i, shapeX->GetDim(i));
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetTiling(optiling::AddCustomTilingFunc);
        this->SetInferShape(optiling::AddCustomInferShapeFunc);
    }
};

OP_ADD(AddCustom);

} // namespace ops
