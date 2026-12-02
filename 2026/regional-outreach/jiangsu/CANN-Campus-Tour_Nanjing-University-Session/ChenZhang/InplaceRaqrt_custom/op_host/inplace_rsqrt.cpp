/**
 * \file inplace_rsqrt.cpp
 * \brief InplaceRsqrt 算子 Host 侧实现：算子原型（OpDef）、Shape/DataType 推导、Tiling。
 *
 * 算子语义：self = 1 / sqrt(self)，原地覆盖输入张量。
 *   - 输入 self：float16 / ND，4 维动态 shape [N4, N3, N2, N1]
 *   - 输出 out  ：float16 / ND，shape、dtype 与 self 一致
 *
 * 关于“原地”：
 *   框架侧调用时把输出张量指向输入（同一个 aclnn 张量）即为严格原地；
 *   Kernel 侧无条件把结果写回 self 的显存，因此即使框架分配了独立输出 buffer，
 *   也能保证 self 被覆盖（同时再写一份到 out，见 op_kernel/inplace_rsqrt.cpp）。
 */
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/inplace_rsqrt_tiling.h"
#include "../op_kernel/tiling_key_inplace_rsqrt.h"

namespace optiling {
// 单个 Tile 占用的 UB 字节数，与 kernel 侧保持一致
constexpr uint32_t TILE_BYTES = 16 * 1024;
// 每个 AI Core 至少处理的元素个数，用于限制启用的核数
constexpr uint32_t MIN_LEN_PER_CORE = 1024;
// Ascend 910B 单算子最大 AIV 核数
constexpr uint32_t MAX_BLOCK_DIM = 40;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 取输入 self 的张量信息：dtype 用于 tiling key 选择与元素位宽计算
    const gert::Tensor *tensorSelf = context->GetRequiredInputTensor(0);
    if (tensorSelf == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t DT_X = static_cast<uint32_t>(tensorSelf->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    InplaceRsqrtTilingData *tiling = context->GetTilingData<InplaceRsqrtTilingData>();

    // 4 维 [N4, N3, N2, N1] 展平：元素级算子只关心总元素个数
    const gert::Shape &selfShape = context->GetInputShape(0)->GetStorageShape();
    uint64_t totalLength = 1;
    for (size_t i = 0; i < selfShape.GetDimNum(); ++i) {
        totalLength *= static_cast<uint64_t>(selfShape.GetDim(i));
    }
    if (totalLength == 0) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = static_cast<uint32_t>(totalLength);

    // 单个 Tile 能放下的元素个数：16KB / 元素位宽
    const uint32_t dtypeSize = (tensorSelf->GetDataType() == ge::DT_FLOAT16) ? 2 : 4;
    tiling->tileLength = TILE_BYTES / dtypeSize;

    // 依据元素总数选择核数：每核至少 MIN_LEN_PER_CORE 个元素，且不超过 MAX_BLOCK_DIM
    uint32_t blockDim = static_cast<uint32_t>((totalLength + MIN_LEN_PER_CORE - 1) / MIN_LEN_PER_CORE);
    if (blockDim == 0) {
        blockDim = 1;
    }
    if (blockDim > MAX_BLOCK_DIM) {
        blockDim = MAX_BLOCK_DIM;
    }
    context->SetBlockDim(blockDim);

    // 原地算子不额外申请 GM workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 元素级算子：输出 shape 与输入 shape 完全一致
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    gert::Shape *outShape = context->GetOutputShape(0);
    *outShape = *selfShape;
    return GRAPH_SUCCESS;
}

// 输出 dtype 跟随输入 self
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class InplaceRsqrt : public OpDef {
public:
    explicit InplaceRsqrt(const char *name) : OpDef(name)
    {
        // 输入 self：float16 / ND，4 维 [N4, N3, N2, N1]，计算结果原地覆盖它
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 out：与 self 同 shape/dtype；调用时传入同一块张量即为严格原地
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(InplaceRsqrt);
}  // namespace ops
