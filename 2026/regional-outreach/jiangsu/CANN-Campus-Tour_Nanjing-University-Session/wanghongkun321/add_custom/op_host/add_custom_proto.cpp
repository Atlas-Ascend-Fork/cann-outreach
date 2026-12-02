/**
 * @file    add_custom_proto.cpp
 * @brief   AddCustom 算子原型注册（算子定义）
 *
 *          定义算子的输入/输出张量、数据类型以及 Shape 推导函数，
 *          CANN 算子框架通过该原型完成算子注册与图编译期的形状推导。
 *
 *          算子功能：z = x + y（逐元素加法）
 *          数据类型：float16；数据格式：ND；Shape：2 维 [N2, N1]
 *
 *          本文件编译为 libcust_op_proto.so，安装至算子包 op_proto/ 目录。
 */
#include <vector>

#include "register.h"

namespace {

/**
 * @brief Shape 推导函数：z = x + y，输出 z 的 shape 与输入 x 保持一致
 */
ge::graphStatus_t ShapeInfer(ge::shape_infer::ShapeInferSession& session,
                             ge::shape_infer::ShapeInferOption& options)
{
    // 下标 0 为输入张量 x
    auto xShape = session.GetInputShape(0);
    // 输出张量 z 与 x 同 shape
    session.SetOutputShape(0, xShape);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 静态 Shape 推导函数（InferShape），本算子无需额外处理
 */
ge::graphStatus_t InferShape(const std::vector<ge::Operator>& op, ge::Shape& outputShape)
{
    return ge::GRAPH_SUCCESS;
}

}  // namespace

namespace ge {
namespace op {

REGISTER_OP(AddCustom)
    .Input("x", float16)     // 输入张量 x，float16，ND 格式
    .Input("y", float16)     // 输入张量 y，float16，ND 格式，与 x 同 shape
    .Output("z", float16)    // 输出张量 z，float16，ND 格式，shape 与 x 一致
    .ShapeFn(ShapeInfer)
    .InferShapeFn(InferShape);

}  // namespace op
}  // namespace ge
