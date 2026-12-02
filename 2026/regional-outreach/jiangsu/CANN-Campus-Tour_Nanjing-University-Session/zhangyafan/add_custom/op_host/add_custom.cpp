/**
 * add_custom 算子 Host 侧实现
 * 包含：算子原型注册、Shape 推导、Tiling 实现
 * 功能：z = x + y，逐元素加法（float16 / ND / 2 维 [N2, N1]）
 */

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace ops {

// Host 与 Kernel 共同约定的默认分块参数
constexpr uint32_t TILE_NUM_DEFAULT = 8;

// Tiling 数据结构定义：Host 侧填充，Kernel 侧通过 GET_TILING_DATA 读取
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 张量元素总数
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);      // 每个 Core 的分块数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

// Shape 推导：校验 x/y 均为 2 维且同形，z 与 x 同形
static graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 2 || yShape->GetDimNum() != 2) {
        return GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape->GetDimNum(); i++) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return GRAPH_FAILED;
        }
    }
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// Tiling 实现：计算总元素数并设置核间、核内切分参数
static graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;
    uint32_t totalLength = context->GetInputShape(0)->GetStorageShape().GetShapeSize();

    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t coreNum = platform->GetCoreNumAic();
    if (coreNum == 0) {
        coreNum = 1;
    }

    uint32_t blockDim = coreNum;
    uint32_t tileNum = TILE_NUM_DEFAULT;
    // 保证每个 Core 的 blockLength、每个 tile 的 tileLength 均可整除
    while (totalLength % blockDim != 0 && blockDim > 1) {
        blockDim--;
    }
    while (totalLength % (blockDim * tileNum) != 0 && tileNum > 1) {
        tileNum--;
    }

    context->SetBlockDim(blockDim);

    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return GRAPH_SUCCESS;
}

// 算子原型注册
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("z")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(InferShapeFunc);
        this->AICore().SetTiling("AddCustom");
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
