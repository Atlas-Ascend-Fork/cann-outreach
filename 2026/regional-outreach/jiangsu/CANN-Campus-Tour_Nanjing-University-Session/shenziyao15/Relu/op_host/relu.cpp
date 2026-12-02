// Relu 算子 Host 侧实现：算子注册、Shape 推导、数据类型推导与 Tiling 计算
#include "register/op_def_registry.h"
#include "relu_tiling.h"

using namespace ge;

namespace optiling {
// Tiling 计算：按核数切分数据，填写 ReluTilingData
static ge::graphStatus ReluTilingFunc(gert::TilingContext *context)
{
    auto shape = context->GetInputShape(0)->GetStorageShape();
    uint32_t totalLength = 1;
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(shape.GetDim(i));
    }

    // 计算使用的核数，保证每核至少处理 minPerBlock 个元素
    const uint32_t minPerBlock = 4096;
    uint32_t blockDim = 8;
    while (blockDim > 1 && (totalLength + blockDim - 1) / blockDim < minPerBlock) {
        blockDim--;
    }
    // 每核处理元素数（向上取整，尾部由 Kernel 负责处理）
    uint32_t blockLength = (totalLength + blockDim - 1) / blockDim;
    // 每次搬运/计算的 tile 大小（32 的倍数，满足 32B 对齐拷贝）
    const uint32_t tileLength = 4096;

    ReluTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_blockLength(blockLength);
    tiling.set_tileLength(tileLength);

    context->SetBlockDim(blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// Shape 推导：输出与输入同 Shape（4 维 [N4, N3, N2, N1]）
static graphStatus ReluInferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x = context->GetInputShape(0);
    gert::Shape *y = context->GetOutputShape(0);
    if (x == nullptr || y == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *y = *x;
    return ge::GRAPH_SUCCESS;
}

// 数据类型推导：输出与输入一致（float16）
static ge::graphStatus ReluInferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

// 注册算子：输入 x、输出 y，float16 + ND
IMPL_OP(Relu)
    .InferShape(ge::ReluInferShape)
    .InferDataType(ge::ReluInferDataType)
    .Tiling(optiling::ReluTilingFunc);
