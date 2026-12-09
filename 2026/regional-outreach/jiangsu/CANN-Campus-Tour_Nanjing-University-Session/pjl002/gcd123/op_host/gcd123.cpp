/**
 * gcd123 算子 Host 侧实现：
 *   1. 算子原型注册（ops 命名空间，OpDef 派生类）
 *   2. Shape 推导 InferShape（numpy 风格广播，右侧对齐）
 *   3. Tiling 实现 TilingFunc（输出区间信息 + Shape 传给核侧）
 *
 * 说明：
 *   - 若工程骨架（msopgen 生成）中的 include 与下方不同，以骨架为准，
 *     本文件仅依赖 gert::TilingContext / gert::InferShapeContext /
 *     ge::graphStatus 与 gcd123_tiling.h 中的 TilingData。
 *   - AICore().AddConfig 中的型号请按实际 AI 处理器替换
 *     （ascend910b / ascend910_93 / ascend310p 等）。
 */
#include <cstddef>
#include <cstdint>

#include "register/op_def_register.h"
#include "register/tilingdata_base.h"
#include "tiling/gert/context/infer_shape_context.h"
#include "tiling/gert/context/tiling_context.h"

#include "gcd123_tiling.h"

namespace optiling {

constexpr size_t MAX_DIM = 4;

// 参与计算的 AI Core 数量（8 核；核侧按连续区间自动切分，
// 总元素数不足时多余核自动空转）
constexpr uint32_t BLOCK_DIM = 8;

/**
 * 将 Shape 读取为右侧对齐的 4 维数组（缺失的前导维补 1）
 */
static void FillPadded4D(const gert::Shape *shape, int64_t padded[MAX_DIM])
{
    for (size_t k = 0; k < MAX_DIM; ++k) {
        padded[k] = 1;
    }
    const size_t dimCount = shape->GetDimCount();
    for (size_t i = 0; i < dimCount; ++i) {
        padded[MAX_DIM - dimCount + i] = shape->GetDim(i);
    }
}

/**
 * Shape 推导：out = broadcast(self, other)
 * 规则：右侧对齐，逐维 (s == 1) | (o == 1) | (s == o)，否则失败。
 */
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (selfShape->GetDimCount() > MAX_DIM || otherShape->GetDimCount() > MAX_DIM) {
        return ge::GRAPH_FAILED;
    }

    int64_t s[MAX_DIM];
    int64_t o[MAX_DIM];
    FillPadded4D(selfShape, s);
    FillPadded4D(otherShape, o);

    int64_t out[MAX_DIM];
    for (size_t k = 0; k < MAX_DIM; ++k) {
        if (s[k] == 1) {
            out[k] = o[k];
        } else if (o[k] == 1) {
            out[k] = s[k];
        } else if (s[k] == o[k]) {
            out[k] = s[k];
        } else {
            return ge::GRAPH_FAILED; // 两个输入不可广播
        }
    }

    outShape->SetShape(out, MAX_DIM);
    return ge::GRAPH_SUCCESS;
}

/**
 * Tiling 实现：
 *   - 输出总元素数、输出 Shape、两个输入的 4 维补全 Shape
 *   - 多核切分细节（每核区间）由核侧根据 GetBlockIdx/GetBlockNum 计算
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    const gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int64_t out[MAX_DIM];
    int64_t s[MAX_DIM];
    int64_t o[MAX_DIM];
    FillPadded4D(outShape, out);
    FillPadded4D(selfShape, s);
    FillPadded4D(otherShape, o);

    int64_t total = 1;
    for (size_t k = 0; k < MAX_DIM; ++k) {
        total *= out[k];
    }

    context->SetBlockDim(BLOCK_DIM);

    Gcd123TilingData tiling;
    tiling.set_outTotal(total);
    tiling.set_outShape(out);
    tiling.set_selfShape(s);
    tiling.set_otherShape(o);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 本算子不使用 workspace
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace != nullptr) {
        workspace[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

// 算子原型注册（算子类型名：gcd123，与任务要求一致）
class gcd123 : public OpDef {
public:
    explicit gcd123(const char *name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 Shape 推导与 Tiling 函数
        this->SetInferShape(optiling::InferShape);
        this->AICore().SetTiling(optiling::TilingFunc);
        // 注册算子支持的 AI 处理器型号，请替换为实际型号
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(gcd123);

} // namespace ops
