#include "relu_tiling.h"

#include "register/op_def_registry.h"

using namespace ge;

namespace optiling {
// 计算 tiling：遍历输入 Shape 求元素总数，写入 tiling 数据
static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t totalLength = 1;
    for (auto dim : xShape->GetStorageShape()) {
        totalLength *= static_cast<uint32_t>(dim);
    }

    ReluTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.SaveToBuffer(context->RawTilingData()->GetData(), context->RawTilingData()->GetDataSize());
    context->RawTilingData()->SetDataSize(tiling.GetDataSize());

    // 单核处理即可覆盖常规规模，避免核间切分对齐问题
    context->SetBlockDim(1);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {
// 算子注册：单输入 x、单输出 y，float16，ND 格式
class Relu : public OpDef {
 public:
    explicit Relu(const char* name) : OpDef(name)
    {
        this->Input("x")
            .Param()
            .DataType({ge::DT_FLOAT16})
            .End();

        this->Output("y")
            .Param()
            .DataType({ge::DT_FLOAT16})
            .End();

        // 输出 Shape 与输入一致
        this->SetInferShapeFunction(
            [](gert::InferShapeContext* context) -> ge::GraphStatus {
                const gert::Shape* xShape = context->GetInputShape(0);
                gert::Shape* yShape = context->GetOutputShape(0);
                if (xShape == nullptr || yShape == nullptr) {
                    return ge::GRAPH_FAILED;
                }
                *yShape = *xShape;
                return ge::GRAPH_SUCCESS;
            });

        this->AICore().SetTiling(optiling::ReluTilingFunc);
    }
};

OP_ADD(Relu);
}  // namespace ops
