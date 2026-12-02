/**
 * @file    op_def.cc
 * @brief   add_custom 算子 Host 侧算子定义与注册
 *
 * 向 GE 注册 add_custom 算子，声明其输入/输出、数据类型与数据格式：
 *   - 输入 x：2 维 [N2, N1]，float16，ND
 *   - 输入 y：2 维 [N2, N1]，float16，ND
 *   - 输出 z：2 维 [N2, N1]，float16，ND，z = x + y
 */
#include "register/op_def_registry.h"

namespace ge {
namespace {

// 算子名称
constexpr char const *OP_NAME = "add_custom";
// 输入/输出名称
constexpr char const *INPUT_X = "x";
constexpr char const *INPUT_Y = "y";
constexpr char const *OUTPUT_Z = "z";
// 张量维数
constexpr int32_t TENSOR_DIM = 2;

// 算子定义构建器：声明输入/输出的格式、维数与数据类型
class AddCustomDefBuilder : public OpDefBuilder<AddCustomDefBuilder> {
public:
    AddCustomDefBuilder() {
        // 设置算子名称
        SetName(OP_NAME);

        // 输入 x：2 维 [N2, N1]，float16，ND
        OP_ADD_INPUT(INPUT_X)
            .Format(ge::FORMAT_ND)
            .SetDim(TENSOR_DIM)
            .DataType(ge::DT_FLOAT16)
            .Build();

        // 输入 y：2 维 [N2, N1]，float16，ND
        OP_ADD_INPUT(INPUT_Y)
            .Format(ge::FORMAT_ND)
            .SetDim(TENSOR_DIM)
            .DataType(ge::DT_FLOAT16)
            .Build();

        // 输出 z：2 维 [N2, N1]，float16，ND
        OP_ADD_OUTPUT(OUTPUT_Z)
            .Format(ge::FORMAT_ND)
            .SetDim(TENSOR_DIM)
            .DataType(ge::DT_FLOAT16)
            .Build();
    }
};

// 注册 add_custom 算子
REGISTER_OP(OP_NAME)
    .Builder<AddCustomDefBuilder>()
    .Build();

}  // namespace
}  // namespace ge
