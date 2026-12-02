/*!
 * \file relu.cpp
 * \brief Relu 算子 Host 侧实现：算子注册、Shape 推导、Tiling 实现
 *
 * 算子功能：逐元素 ReLU 激活，y = max(0, x)
 * 输入：x，float16，4 维 [N4, N3, N2, N1]，ND 格式
 * 输出：y，与输入同 dtype、同 Shape、同格式
 */

#include "register/op_def_registry.h"

#include "relu_tiling.h"

namespace ge {

/*!
 * \brief Relu Shape 推导：输出 Shape 与输入 Shape 完全一致
 */
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    gert::Shape* outputShape = context->GetOutputShape(0);
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace optiling {

// 启动的 AI Core 数量（910B 系列 AIV Core 数上限为 20，取 8 兼顾负载与内存）
constexpr uint32_t BLOCK_DIM = 8;
// 单个 UB 分片的目标元素数量（float16：16384 元素 = 32KB）
constexpr uint32_t TILE_LEN_TARGET = 16384;
// 每个核内分片数量上限
constexpr uint32_t MAX_TILE_NUM = 8;
// MTE 搬移 32 字节对齐，float16 对应 16 个元素
constexpr uint32_t ALIGNED_ELEM = 16;

/*!
 * \brief Relu Tiling 实现
 *
 * TilingData 布局：
 *   totalLength = N4 * N3 * N2 * N1
 *   blockLength = ceil(totalLength / BLOCK_DIM)
 *   tileNum     = ceil(blockLength / TILE_LEN_TARGET)，截断至 [1, MAX_TILE_NUM]
 *   tileLength  = ceil(blockLength / tileNum)，并按 32B（16 个 fp16 元素）对齐
 * Kernel 侧按 blockLength 偏移取数，逐分片处理并处理尾块。
 */
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    TilingData tiling;

    // 总元素数量：4 维 Shape [N4, N3, N2, N1] 各维乘积
    uint32_t totalLength = static_cast<uint32_t>(context->GetInputTensor(0)->GetShapeSize());

    // 每个核处理的元素数量（向上取整，避免丢失尾块）
    uint32_t blockLength = (totalLength + BLOCK_DIM - 1) / BLOCK_DIM;

    // 每个核内分片数量
    uint32_t tileNum = (blockLength + TILE_LEN_TARGET - 1) / TILE_LEN_TARGET;
    if (tileNum < 1) {
        tileNum = 1;
    }
    if (tileNum > MAX_TILE_NUM) {
        tileNum = MAX_TILE_NUM;
    }

    // 每个分片的元素数量（向上取整并按 32B 对齐）
    uint32_t tileLength = (blockLength + tileNum - 1) / tileNum;
    tileLength = ((tileLength + ALIGNED_ELEM - 1) / ALIGNED_ELEM) * ALIGNED_ELEM;
    if (tileLength == 0) {
        tileLength = ALIGNED_ELEM;
    }

    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_blockLength(blockLength);
    tiling.set_tileNum(tileNum);
    tiling.set_tileLength(tileLength);

    // 序列化 TilingData 下发 Kernel
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 仅支持 float16 一种调度模式，Tiling Key 固定为 1
    context->SetTilingKey(1);

    // Relu 为逐元素算子，无需 workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

/*!
 * \brief Relu 算子原型注册
 */
class Relu : public OpDef {
public:
    explicit Relu(const char* name) : OpDef(name)
    {
        // 输入 x：float16，ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 输出 y：与输入同 dtype、同格式
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // 关联 Shape 推导函数
        this->SetInferShape(ge::InferShape);
        // 关联 Tiling 函数
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 注册支持的 AI 处理器型号，请按实际环境替换
        this->AICore().AddConfig("ascend910b");
    }
};

// 注册算子
OP_ADD(Relu);

} // namespace ops
