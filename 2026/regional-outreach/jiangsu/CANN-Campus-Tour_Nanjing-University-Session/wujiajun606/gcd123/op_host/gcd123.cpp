/*
 * Gcd123 算子 Host 侧实现
 *  - 算子原型注册（OpDef + OP_ADD）
 *  - 入图 Shape 推导（InferShape：out = broadcast(self, other)）
 *  - Tiling 实现（TilingFunc：校验 Broadcast / UB 容量，填充 TilingData）
 */
#include "gcd123_tiling.h"
#include "register/op_def_registry.h"

namespace {

// NumPy 风格 4 维 Broadcast：高位维度按 1 补齐，逐维要求相等或一方为 1。
// aPad / bPad 输出补齐后的输入形状，outShape 输出 Broadcast 结果形状。
bool ComputeBroadcastShape(const gert::Shape &a, const gert::Shape &b,
                           int64_t aPad[4], int64_t bPad[4], int64_t outShape[4])
{
    for (int32_t i = 0; i < 4; ++i) {
        int64_t da = (i < a.GetDimCount()) ? a.GetDim(i) : 1;
        int64_t db = (i < b.GetDimCount()) ? b.GetDim(i) : 1;
        if (da <= 0 || db <= 0) {
            return false;
        }
        aPad[i] = da;
        bPad[i] = db;
        if (da == 1) {
            outShape[i] = db;
        } else if (db == 1) {
            outShape[i] = da;
        } else if (da == db) {
            outShape[i] = da;
        } else {
            return false;
        }
    }
    return true;
}

} // namespace

namespace optiling {
constexpr uint32_t BLOCK_DIM = 1;                // gcd123 由单个 AIC 整体计算
constexpr uint32_t UB_TOTAL_BYTES = 192 * 1024;  // Ascend AI Core UB 总容量
constexpr uint32_t DTYPE_BYTES = 2;              // float16

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;

    const gert::Shape &selfShape = context->GetInputTensor(0)->GetOriginShape();
    const gert::Shape &otherShape = context->GetInputTensor(1)->GetOriginShape();

    int64_t selfPad[4] = {0};
    int64_t otherPad[4] = {0};
    int64_t outShape[4] = {0};
    if (!ComputeBroadcastShape(selfShape, otherShape, selfPad, otherPad, outShape)) {
        // self / other 不满足 Broadcast 关系
        return ge::GRAPH_FAILED;
    }

    uint32_t selfTotal = static_cast<uint32_t>(selfShape.GetShapeSize());
    uint32_t otherTotal = static_cast<uint32_t>(otherShape.GetShapeSize());
    uint32_t outTotal = static_cast<uint32_t>(outShape[0]) * static_cast<uint32_t>(outShape[1])
                       * static_cast<uint32_t>(outShape[2]) * static_cast<uint32_t>(outShape[3]);

    // UB 容量校验：self / other / out 三个 buffer 全部驻留 UB
    if (DTYPE_BYTES * (selfTotal + otherTotal + outTotal) > UB_TOTAL_BYTES) {
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(BLOCK_DIM);

    tiling.set_selfShape0(static_cast<uint32_t>(selfPad[0]));
    tiling.set_selfShape1(static_cast<uint32_t>(selfPad[1]));
    tiling.set_selfShape2(static_cast<uint32_t>(selfPad[2]));
    tiling.set_selfShape3(static_cast<uint32_t>(selfPad[3]));
    tiling.set_otherShape0(static_cast<uint32_t>(otherPad[0]));
    tiling.set_otherShape1(static_cast<uint32_t>(otherPad[1]));
    tiling.set_otherShape2(static_cast<uint32_t>(otherPad[2]));
    tiling.set_otherShape3(static_cast<uint32_t>(otherPad[3]));
    tiling.set_outShape0(static_cast<uint32_t>(outShape[0]));
    tiling.set_outShape1(static_cast<uint32_t>(outShape[1]));
    tiling.set_outShape2(static_cast<uint32_t>(outShape[2]));
    tiling.set_outShape3(static_cast<uint32_t>(outShape[3]));
    tiling.set_selfTotal(selfTotal);
    tiling.set_otherTotal(otherTotal);
    tiling.set_outTotal(outTotal);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(1);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);

    int64_t selfPad[4] = {0};
    int64_t otherPad[4] = {0};
    int64_t out[4] = {0};
    if (!ComputeBroadcastShape(*selfShape, *otherShape, selfPad, otherPad, out)) {
        return GRAPH_FAILED;
    }

    outShape->SetDimCount(4);
    for (int32_t i = 0; i < 4; ++i) {
        outShape->SetDim(i, out[i]);
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // 关联 Shape 推导函数
        this->SetInferShape(ge::InferShape);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 注册算子支持的 AI 处理器型号，请替换为实际型号（npu-smi info 查询）
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Gcd123);
} // namespace ops
