/**
 * @file atanh_def.cpp
 * @brief atanh 算子 Host 侧注册
 *
 * 注册算子 MyAtanh：1 个输入 x、1 个输出 y，
 * 绑定 Shape 推断函数 AtanhInferShape 与 Tiling 函数 AtanhTiling。
 */
#include "atanh.h"

namespace ops {

/**
 * @brief 注册 atanh 算子
 *
 * 说明：为避免与 CANN 内置 atanh 算子重名，注册名使用 MyAtanh；
 * 若确认运行环境无内置 atanh 算子，可改为 Atanh。
 */
REGISTER_OP("MyAtanh")
    .Input("x")
    .Output("y")
    .InferShape(AtanhInferShape)
    .Tiling(AtanhTiling)
    .Register();

}  // namespace ops
