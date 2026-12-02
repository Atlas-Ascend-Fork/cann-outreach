#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace optiling {

// 单个 tile 的最大元素个数: float16 下 8192 元素 = 16KB,
// 3 条队列 x 双缓冲共占用 96KB UB, 小于 UB 容量
constexpr uint32_t MAX_TILE_LENGTH = 8192;
// tile 长度按 16 个元素(32 字节)对齐, 保证 GM/UB 搬移效率
constexpr uint32_t TILE_ALIGN = 16;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);
    uint32_t totalLength = static_cast<uint32_t>(xShape->GetStorageShape().GetShapeSize());

    // 计算 tile 长度: 不超过 MAX_TILE_LENGTH, 并向上按 TILE_ALIGN 对齐
    uint32_t tileLength = totalLength < MAX_TILE_LENGTH ? totalLength : MAX_TILE_LENGTH;
    tileLength = (tileLength + TILE_ALIGN - 1) / TILE_ALIGN * TILE_ALIGN;
    if (tileLength == 0) {
        tileLength = TILE_ALIGN;
    }

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(tileLength);

    // 单核处理, 兼容任意 2D 形状
    context->SetBlockDim(1);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 形状推导: 校验两输入均为 2 维且形状一致, 输出与输入同形状
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape->GetDimNum() != 2 || yShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    if (*xShape != *yShape) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 数据类型推导: 输出为 float16
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    AddCustom(const string &name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend310p");
    }
};
OP_ADD(AddCustom);
}  // namespace ops
