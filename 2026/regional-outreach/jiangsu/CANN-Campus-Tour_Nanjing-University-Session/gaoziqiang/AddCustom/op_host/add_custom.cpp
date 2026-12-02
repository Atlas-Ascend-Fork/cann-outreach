#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

constexpr uint32_t MAX_CORE_NUM = 8;  // 使用的 AI Core 数量上限
constexpr uint32_t MAX_TILE_NUM = 8;  // 每核内部再切的分块数

namespace ops {

// Host 侧 Tiling 实现：根据输入 shape 计算核数与分块数，并下发给 Kernel
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr || xShape->GetStorageShape().GetDimNum() != 2) {
        return ge::GRAPH_FAILED; // 仅支持 2 维 [N1, N2]
    }

    // 2维张量元素总数 totalLength = N1 * N2
    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(xShape->GetStorageShape().GetDim(i));
    }
    if (totalLength == 0) {
        return ge::GRAPH_FAILED;
    }

    // 开核数：不超过 MAX_CORE_NUM，且保证 totalLength 能被核数整除
    uint32_t coreNum = MAX_CORE_NUM;
    while (coreNum > 1 && totalLength % coreNum != 0) {
        coreNum--;
    }

    // 每核分块数：尽量取大值，保证 blockLength 能被 tileNum * BUFFER_NUM 整除
    uint32_t blockLength = totalLength / coreNum;
    uint32_t tileNum = MAX_TILE_NUM;
    while (tileNum > 1 && (blockLength % (tileNum * 2) != 0)) {
        tileNum--;
    }

    context->SetBlockDim(coreNum);

    AddCustomTilingData tilingData;
    tilingData.set_totalLength(totalLength);
    tilingData.set_tileNum(tileNum);
    tilingData.SaveTo(context->GetRawTilingDataPointer(), context->GetRawTilingDataSize());

    return ge::GRAPH_SUCCESS;
}

// 算子原型注册：输入 x、y，输出 z，均为 float16 / ND
class AddCustom : public OpDef {
public:
    AddCustom() : OpDef("AddCustom")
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
    }
};

OP_ADD(AddCustom);
IMPL_OP(AddCustom).Tiling(TilingFunc);

} // namespace ops
