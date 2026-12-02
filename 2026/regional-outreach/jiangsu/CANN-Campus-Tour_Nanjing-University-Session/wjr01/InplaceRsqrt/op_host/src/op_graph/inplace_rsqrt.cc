/**
 * @file inplace_rsqrt.cc
 * @brief InplaceRsqrt 的图（GE）算子注册。
 *
 * 声明算子的输入/输出、形状/类型/格式推导，并绑定 Tiling 函数。
 * 目标环境：CANN 8.x 图模式（graph）。不同小版本的注册宏签名可能略有差异，
 * 按需微调本文件即可，算子语义保持不变。
 *
 * 算子为【原位（in-place）】算子：输出 "out" 与输入 "self" 别名（指向同一块
 * GM 内存），Kernel 将计算结果直接写回 self 内存。
 */
#include "register/op_def_register.h"
#include "tiling/platform.h"

#include "common.h"
#include "inplace_rsqrt_tiling.h"

namespace ge {

// Tiling 实现（定义于 inplace_rsqrt_tiling.cpp）
TError InplaceRsqrtTiling(TilingContext *context);

/**
 * 形状推导：输出形状 = 输入形状（逐元素原位算子，形状不变）。
 */
TError InferShape(OpDef *opDef)
{
    const auto *inDesc = opDef->GetInputDesc(0);
    auto *outDesc = opDef->GetOutputDesc(0);
    outDesc->SetShape(inDesc->GetShape());
    return ge::SUCCESS;
}

/**
 * 数据类型推导：输出与输入一致（DT_FLOAT16 / half）。
 */
TError InferDataType(OpDef *opDef)
{
    opDef->GetOutputDesc(0)->SetDataType(opDef->GetInputDesc(0)->GetDataType());
    return ge::SUCCESS;
}

/**
 * 数据格式推导：保持 ND。
 */
TError InferFormat(OpDef *opDef)
{
    opDef->GetOutputDesc(0)->SetFormat(Format::ND);
    return ge::SUCCESS;
}

REGISTER_OPERATOR(InplaceRsqrt, InplaceRsqrtOpDef)
{
    OpDefBuilder builder(OP_NAME, "InplaceRsqrt");

    // 输入：self，float16，ND，4 维 [N4, N3, N2, N1]
    builder.Input("self", DataType::DT_FLOAT16, Format::ND);
    // 输出：out（原位，别名 self），float16，ND
    builder.Output("out", DataType::DT_FLOAT16, Format::ND);

    builder.InferShape(&InferShape);
    builder.InferDataType(&InferDataType);
    builder.InferFormat(&InferFormat);

    // 绑定 Tiling 函数
    builder.SetTiling(&InplaceRsqrtTiling);

    return builder.Build();
}

}  // namespace ge
