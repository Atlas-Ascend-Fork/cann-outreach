/**
 * gcd123 Host 侧实现：
 *   1. 算子原型注册（namespace ops）
 *   2. InferShape / InferDataType（namespace ge，broadcast 形状推导）
 *   3. Tiling 实现（namespace optiling）
 */
#include <cstdint>

#include "../op_kernel/gcd123_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 算子使用的 AI Core 数量（必须 <= 目标芯片的 AI Core 总数，910B 为 20 个）
constexpr uint32_t NUM_BLOCKS = 16;
constexpr int64_t DIM_NUM = 4;

// 计算 broadcast 后的形状：逐维要求相等或其一为 1，结果取较大值
static bool CalcBroadcastShape(const int64_t *a, const int64_t *b, int64_t *out)
{
    for (int64_t i = 0; i < DIM_NUM; ++i) {
        if (a[i] != b[i] && a[i] != 1 && b[i] != 1) {
            return false;
        }
        out[i] = (a[i] > b[i]) ? a[i] : b[i];
    }
    return true;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    gert::Shape selfShape = context->GetInputShape(0)->GetOriginShape();
    gert::Shape otherShape = context->GetInputShape(1)->GetOriginShape();

    if (selfShape.GetDimNum() != DIM_NUM || otherShape.GetDimNum() != DIM_NUM) {
        return ge::GRAPH_FAILED;
    }

    int64_t s[DIM_NUM];
    int64_t o[DIM_NUM];
    int64_t out[DIM_NUM];
    for (int64_t i = 0; i < DIM_NUM; ++i) {
        s[i] = selfShape.GetDim(i);
        o[i] = otherShape.GetDim(i);
    }

    // aclnn 单算子调用不经过 InferShape，这里再做一次 broadcast 合法性校验
    if (!CalcBroadcastShape(s, o, out)) {
        return ge::GRAPH_FAILED;
    }

    int64_t outSize = 1;
    for (int64_t i = 0; i < DIM_NUM; ++i) {
        outSize *= out[i];
    }

    Gcd123TilingData *tiling = context->GetTilingData<Gcd123TilingData>();
    for (int64_t i = 0; i < DIM_NUM; ++i) {
        tiling->selfShape[i] = s[i];
        tiling->otherShape[i] = o[i];
        tiling->outShape[i] = out[i];
    }
    tiling->outSize = outSize;
    tiling->coreSize = (outSize + NUM_BLOCKS - 1) / NUM_BLOCKS;

    context->SetSimdNumBlocks(NUM_BLOCKS);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 输出 shape = self 与 other 的 broadcast 结果（4 维，逐维相等或为 1）
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);

    if (selfShape->GetDimNum() != optiling::DIM_NUM || otherShape->GetDimNum() != optiling::DIM_NUM) {
        return GRAPH_FAILED;
    }

    for (int64_t i = 0; i < optiling::DIM_NUM; ++i) {
        int64_t a = selfShape->GetDim(i);
        int64_t b = otherShape->GetDim(i);
        if (a != b && a != 1 && b != 1) {
            return GRAPH_FAILED;  // 两个输入不满足 Broadcast 关系
        }
        outShape->SetDim(i, (a > b) ? a : b);
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
// 算子名称为 gcd123（类名与算子名保持一致，保证注册名正确）
class gcd123 : public OpDef {
public:
    explicit gcd123(const char *name) : OpDef(name)
    {
        this->Input("self").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("other").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");  // 与 CMake 的 ASCEND_SOC_SERIES 保持一致
    }
};
OP_ADD(gcd123);
}  // namespace ops
