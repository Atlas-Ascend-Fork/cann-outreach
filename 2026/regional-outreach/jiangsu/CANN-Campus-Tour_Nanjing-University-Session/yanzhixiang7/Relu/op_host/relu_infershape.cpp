/*!
 * \file relu_infershape.cpp
 * \brief Relu算子的shape推理和数据类型推理实现
 *
 * - InferShape：Relu为逐元素算子，输出shape与输入shape一致；
 *   本算子要求输入必须为4维（按开发需求），非4维直接报错。
 * - InferDataType：输出数据类型与输入一致；本算子仅支持float16。
 */
#include <string>

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

// 常量索引定义
static constexpr int64_t IDX_0 = 0;
// Relu算子要求的shape维度数（4维）
static constexpr int64_t RELU_DIM_NUM = 4;

/*!
 * \brief 推理Relu算子的输出shape
 *
 * 该函数检索输入张量的shape并将其传播到输出张量。
 * 对于Relu算子，输出shape与输入shape相同，且要求输入为4维。
 *
 * @param context 指向shape推理上下文的指针
 * @return 如果推理成功则返回ge::graphStatus GRAPH_SUCCESS，否则返回错误代码
 */
static ge::graphStatus InferShapeRelu(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeRelu");

    // 获取输入x的shape信息
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // 校验输入必须为4维（开发需求：Shape为4维）
    if (xShape->GetDimNum() != RELU_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "x",
                                               std::to_string(xShape->GetDimNum()) + "D",
                                               "Relu input x must be 4D");
        return GRAPH_FAILED;
    }

    // 获取输出y的shape信息
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // 填充输出shape的维度和大小：输出shape与输入shape一致
    auto xShapeSize = xShape->GetDimNum();
    yShape->SetDimNum(xShapeSize);
    for (size_t i = 0; i < xShapeSize; i++) {
        int64_t dim = xShape->GetDim(i);
        yShape->SetDim(i, dim);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeRelu");
    return GRAPH_SUCCESS;
}

/*!
 * \brief 推理Relu算子的输出数据类型
 *
 * 该函数检索输入张量的数据类型并将其传播到输出张量。
 * 对于Relu算子，输出数据类型与输入数据类型相同，仅支持float16。
 *
 * @param context 指向数据类型推理上下文的指针
 * @return 如果推理成功则返回ge::graphStatus GRAPH_SUCCESS，否则返回错误代码
 */
static ge::graphStatus InferDataTypeRelu(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeRelu");

    // 获取输入x的数据类型
    ge::DataType xDtype = context->GetInputDataType(IDX_0);
    if (xDtype != ge::DT_FLOAT16) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "x",
                                               Ops::Base::ToString(xDtype).c_str(),
                                               "Relu input x must be float16");
        return GRAPH_FAILED;
    }

    // 设置输出的数据类型：与输入一致
    context->SetOutputDataType(IDX_0, xDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeRelu");
    return GRAPH_SUCCESS;
}

// infershape注册入口
// 将shape推理函数和数据类型推理函数注册到系统中
IMPL_OP_INFERSHAPE(Relu).InferShape(InferShapeRelu).InferDataType(InferDataTypeRelu);
} // namespace ops
