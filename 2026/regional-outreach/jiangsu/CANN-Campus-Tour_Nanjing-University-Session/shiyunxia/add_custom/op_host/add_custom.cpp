/**
 * add_custom 算子 Host 侧实现
 * 功能：z = x + y，x/y/z 为 float16、ND 格式的 2 维张量 [N2, N1]
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_util.h"

using namespace ge;

namespace optiling {

const uint32_t BLOCK_DIM = 1;       // 使用 1 个 AI Core
const uint32_t TILE_NUM = 8;        // 每核循环次数（固定切分为 8 段）
const uint32_t MIN_TILE_LENGTH = 1; // 每段最小元素数

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 计算元素总数
    uint32_t totalLength = 1;
    const gert::Shape &shape = xShape->GetStorageShape();
    for (uint32_t i = 0; i < shape.GetDimNum(); i++) {
        totalLength *= shape.GetDim(i);
    }

    // 保证每段至少 MIN_TILE_LENGTH 个元素，防止 tileNum 过大导致除零
    uint32_t tileNum = TILE_NUM;
    if (totalLength < TILE_NUM * MIN_TILE_LENGTH) {
        tileNum = totalLength / MIN_TILE_LENGTH;
        if (tileNum == 0) {
            tileNum = 1;
        }
    }

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);

    context->SetBlockDim(BLOCK_DIM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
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

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910");
        this->AICore().AddConfig("ascend310p");
    }
};

OP_ADD(AddCustom);
} // namespace ops
