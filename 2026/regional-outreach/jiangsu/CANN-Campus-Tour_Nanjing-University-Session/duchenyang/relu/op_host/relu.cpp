/**
 * Relu 算子 Host 侧实现
 *
 * 算子功能：y = max(0, x)，逐元素计算
 *   - 输入 x：4 维 [N4, N3, N2, N1]，float16，ND 格式
 *   - 输出 y：与输入同 shape、同 dtype、同 format
 *
 * 本文件包含：算子原型注册、Shape 推导、Tiling 实现。
 */
#include "relu_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 参与计算的 AICore 核数（block 维度）
const uint32_t BLOCK_DIM = 8;
// 每个核上数据分块个数（与 Kernel 侧 BUFFER_NUM = 2 双缓冲配合）
const uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    TilingData tiling;
    // 输入为 4 维 shape [N4, N3, N2, N1]，GetShapeSize() 返回各维乘积（元素个数）
    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();

    // 多核切分约束：totalLength 必须能被 BLOCK_DIM * TILE_NUM * 2（128 个元素）整除，
    // 即 float16 下为 256B 对齐，保证每个 tile 长度是 16 个 float16 元素（32B）的整数倍，
    // 满足 Vector 数据搬运与计算的硬件对齐要求
    const uint32_t ALIGN_LEN = BLOCK_DIM * TILE_NUM * 2;
    if (totalLength == 0 || totalLength % ALIGN_LEN != 0) {
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(1);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    // Relu 输出 shape 与输入 shape 完全一致
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    *yShape = *xShape;
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Relu : public OpDef
{
public:
    explicit Relu(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 注册算子支持的 AI 处理器型号
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend310p");
    }
};
OP_ADD(Relu);
}  // namespace ops
