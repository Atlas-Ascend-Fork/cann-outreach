#include "atanh_tiling.h"
#include "register/op_def_registry.h"
#include <vector>

namespace optiling {

constexpr uint32_t BLOCK_SIZE = 32;                       // 字节块大小
constexpr uint32_t ELEMS_PER_BLOCK = BLOCK_SIZE / 2;      // float16 每块 16 个元素
constexpr uint32_t CORE_NUM = 8;                          // 默认使用核数

static ge::graphStatus Tiling4Atanh(gert::TilingContext *context)
{
    // 获取输入 shape（4 维：N4, N3, N2, N1）
    const gert::StorageShape *xShape = context->GetInputShape(0);
    OP_CHECK_IF(xShape == nullptr, OP_LOGE("Atanh", "input shape is null"),
                return ge::GRAPH_FAILED);

    uint32_t totalNum = 1;
    auto shape = xShape->GetStorageShape();
    for (uint32_t i = 0; i < shape.GetDimNum(); ++i) {
        totalNum *= static_cast<uint32_t>(shape.GetDim(i));
    }

    TAtanhTilingData tilingData;
    tilingData.set_totalNum(totalNum);
    // 每个 tile 处理 ELEMS_PER_BLOCK 的整数倍，尾块单独处理
    uint32_t tileNum = (totalNum + ELEMS_PER_BLOCK - 1) / ELEMS_PER_BLOCK / CORE_NUM;
    if (tileNum == 0) {
        tileNum = 1;
    }
    tilingData.set_tileNum(tileNum);
    uint32_t usedCore = (totalNum + tileNum * ELEMS_PER_BLOCK - 1) / (tileNum * ELEMS_PER_BLOCK);
    tilingData.set_tailNum(totalNum - (usedCore - 1) * tileNum * ELEMS_PER_BLOCK);

    context->SetBlockDim(CORE_NUM < usedCore ? CORE_NUM : usedCore);
    context->SetTilingKey(0);

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                            context->GetRawTilingData()->GetCapacity());
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {
static ge::graphStatus InferShape4Atanh(gert::InferShapeContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);
    gert::StorageShape *yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_GRAPH(context, xShape);
    OP_CHECK_NULL_WITH_GRAPH(context, yShape);

    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4Atanh(gert::InferDtypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Atanh : public OpDef {
public:
    explicit Atanh(const char *name) : OpDef(name)
    {
        this->Input("x")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->AICore().SetTiling(optiling::TAtanhTilingData::GetTilingKey());

        OpDefCtorHelper::SetTiling(*this, optiling::Tiling4Atanh);
        OpDefCtorHelper::InferShape(*this, ge::InferShape4Atanh);
        OpDefCtorHelper::InferDataType(*this, ge::InferDataType4Atanh);
    }
};

OP_ADD(Atanh);
} // namespace ops
