#include "relu_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform.h"

using namespace ge;

namespace optiling {
const uint32_t TILE_LENGTH = 8192; // 每个 tile 处理 8192 个 fp16 元素（16KB）

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 4D shape [N4,N3,N2,N1] 在 ND 格式下按行优先摊平，只关心总元素个数
    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();

    // 使用全部 AI Vector 核并行，blockDim 不超过总元素数
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t blockDim = platform->GetCoreNumAiv();
    if (blockDim == 0) {
        blockDim = 1;
    }
    if (blockDim > totalLength) {
        blockDim = totalLength;
    }

    TilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(TILE_LENGTH);

    context->SetBlockDim(blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(1);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// 输出 shape 与输入 shape 完全相同（逐元素算子）
static graphStatus InferShapeFunc(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    *yShape = *xShape;
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Relu : public OpDef {
public:
    explicit Relu(const char* name) : OpDef(name)
    {
        // 一个输入 x：float16，ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT16 })
            .Format({ ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND });
        // 一个输出 y：float16，ND
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT16 })
            .Format({ ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND });
        // 关联 shape 推导函数
        this->SetInferShape(ge::InferShapeFunc);
        // 关联 tiling 函数
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 注册算子支持的 AI 处理器型号，请按实际型号替换，如 ascend910b4
        this->AICore().AddConfig("ascendxxx");
    }
};

OP_ADD(Relu);
} // namespace ops
