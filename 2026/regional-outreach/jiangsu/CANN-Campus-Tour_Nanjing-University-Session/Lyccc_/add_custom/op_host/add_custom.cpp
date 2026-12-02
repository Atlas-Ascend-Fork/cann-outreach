/**
 * @file add_custom.cpp
 * @brief Ascend C 算子 add_custom 的 Host 侧实现
 * @brief 对输入张量 x、y 执行逐元素加法: z = x + y
 *
 * 数据类型: float16 (half)
 * 数据格式: ND, Shape 为二维 [N2, N1]
 */

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace ge {

static graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (xShape->DimNum() != yShape->DimNum()) {
        return GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape->DimNum(); i++) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return GRAPH_FAILED;
        }
    }
    /* z 与 x 同形 */
    gert::Shape *zShape = context->GetOutputShape(0);
    if (zShape == nullptr) {
        return GRAPH_FAILED;
    }
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus TilingFunc(gert::TilingContext *context)
{
    /* 单核处理, 与 Kernel 侧 Init 保持一致 */
    context->SetBlockDim(1);

    AddCustomTilingData tilingData;
    uint32_t totalLength = 1;
    const gert::StorageShape *xShape = context->GetInputShape(0);
    for (uint32_t i = 0; i < xShape->GetStorageShape().GetShapeSize(); i++) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }

    /* 计算分片: 每片最多 MAX_TILE_LENGTH 个元素, 且保证整除 (整除不了则单片处理) */
    constexpr uint32_t MAX_TILE_LENGTH = 128 * 1024;
    uint32_t tileLength = totalLength;
    if (totalLength > MAX_TILE_LENGTH) {
        tileLength = (totalLength % MAX_TILE_LENGTH == 0) ? MAX_TILE_LENGTH : totalLength;
    }

    tilingData.set_totalLength(totalLength);
    tilingData.set_tileLength(tileLength);

    context->GetRawTilingDataPointer();
    tilingData.SaveToBuffer(context->GetRawTilingDataPointer(),
                            context->GetRawTilingDataSize());
    context->SetRawTilingData(tilingData.GetDataSize());
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    AddCustom() : OpDef("AddCustom")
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

        this->Attr("kernel_name").AttrType(STRING).SetDefaultValue("");

        this->AICore().SetTiling("TilingFunc");
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910");
        this->AICore().AddConfig("ascend310p");
        this->AICore().AddConfig("ascend310b");
    }
};

OP_ADD(AddCustom);
} // namespace ops
