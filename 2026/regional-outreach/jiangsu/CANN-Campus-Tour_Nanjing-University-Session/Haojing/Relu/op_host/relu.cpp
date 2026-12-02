/**
 * @file relu.cpp
 * @brief Relu 算子 Host 侧实现:Tiling 函数
 *
 * Tiling 函数在 Host CPU 上执行,根据输入 shape 计算切分参数
 * (数据总量、核数等),写入 Tiling 缓冲区后由框架传递给 Kernel 侧。
 */
#include "relu_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8;  // 使用的 AI Core 核数,可按芯片规格调整(如 910B 可用 2/8/20 等)

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    ReluTilingData tiling;

    // 输入为 4 维 ND 格式(如 [N4, N3, N2, N1]),数据在 GlobalMemory 上连续存储,
    // 无格式转换的 padding,总元素个数即各维乘积。
    // 注:CANN 7.x 及更早版本请使用 context->GetInputTensor(0)->GetShapeSize()
    uint32_t totalLength = context->GetInputShape(0)->GetStorageShape().GetShapeSize();

    // 设置 kernel 启动的 AI Core 核数
    context->SetBlockDim(BLOCK_DIM);

    // 写入 tiling 参数
    tiling.set_totalLength(totalLength);

    // 将 tiling 数据序列化到 tiling 缓冲区,运行时由框架传给 Kernel 侧
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 本算子只用到 DataCopy 与 Relu 向量接口,无需申请 workspace,
    // 因此此处不再调用 context->GetWorkspaceSizes(1)

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

// 注册 Tiling 函数,框架在算子执行前自动调用
namespace ge {
static auto RegTilingFunc = TilingFuncRegistrationInfo(optiling::TilingFunc);
}  // namespace ge
