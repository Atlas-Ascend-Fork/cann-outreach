/**
 * add_custom 算子 Host 侧实现：
 *   1. AddCustomTilingFunc：完成 Tiling 切分（元素总数、分片数、核数）；
 *   2. OpDef 注册：声明输入 x、y 与输出 z（float16 / ND），并绑定 Tiling 函数。
 */
#include "add_custom_tiling.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace optiling {

constexpr uint32_t BLOCK_DIM = 1;       // 本实现使用单核（可按需扩展多核切分）
constexpr uint32_t TILE_NUM_DEFAULT = 1; // 单核内不分片，整块处理

static ge::graphStatus AddCustomTilingFunc(gert::TilingContext *context)
{
    // 校验并读取输入形状（x 与 y 同形）
    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = static_cast<uint32_t>(xShape->GetStorageShape().GetShapeSize());

    // 填充 Tiling 参数并下发
    AddCustomTilingData tiling;
    tiling.totalLength = totalLength;
    tiling.tileNum = TILE_NUM_DEFAULT;

    context->SetBlockDim(BLOCK_DIM);
    context->SetTilingKey(0);

    auto *rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr ||
        rawTilingData->GetCapacity() < sizeof(AddCustomTilingData)) {
        return ge::GRAPH_FAILED;
    }
    // 结构体在 Device 侧为平凡可拷贝，直接按内存布局下发
    if (memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(),
                 &tiling, sizeof(AddCustomTilingData)) != EOK) {
        return ge::GRAPH_FAILED;
    }
    rawTilingData->SetDataSize(sizeof(AddCustomTilingData));

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {

class AddCustom : public OpDef {
public:
    AddCustom()
    {
        // 输入 x：float16 / ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoMapping();
        // 输入 y：float16 / ND
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoMapping();
        // 输出 z：float16 / ND
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoMapping();

        // 绑定 Tiling 函数并指定目标芯片型号
        this->AICore().SetTiling(optiling::AddCustomTilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

// 注册算子
OP_ADD(AddCustom);

} // namespace ops
