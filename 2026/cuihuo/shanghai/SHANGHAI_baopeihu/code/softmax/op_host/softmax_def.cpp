/*!
 * \file softmax_def.cpp
 * \brief Softmax 算子定义（单输入单输出 + 整型属性 dim）
 */

/*
 * 对比 tanh_def.cpp / relu_def.cpp 这类逐元素算子：
 *   1. 逐元素算子没有属性（Attr），因为结果只取决于对应位置的元素；
 *      softmax 必须有 dim 属性，否则无从知道沿哪条轴归一化。
 *   2. 这里的 Input/Output 用 .AutoContiguous()：因为 softmax 的 kernel 按
 *      [outer, axisLen, inner] 的 stride 语义访存，必须保证输入是连续张量；
 *      逐元素算子对内存连续性不敏感（逐点计算），通常无需此约束。
 *      非连续的输入会由框架先转成连续拷贝，代价是一次额外搬运。
 */
#include "register/op_def_registry.h"

namespace ops {
class Softmax : public OpDef {
public:
    explicit Softmax(const char* name) : OpDef(name)
    {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
        .AutoContiguous();
    this->Output("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
        .AutoContiguous();

    // 属性：softmax 归一化维度，支持负数索引，默认 -1。
    // 注意类型是 Int（int64），而不是逐元素算子常见的无属性；
    // 这个属性直接决定 tiling 折叠出的 [outer, axisLen, inner] 与 kernel 走哪条路径。
    this->Attr("dim")
        .AttrType(OPTIONAL)
        .Int(-1);

        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(Softmax);
} // namespace ops