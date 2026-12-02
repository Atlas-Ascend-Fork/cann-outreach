/**
 * @file add_custom.cpp
 * @brief add_custom 算子的 Host 侧算子定义（OpDef）注册。
 *
 * 算子功能：z = x + y，逐元素加法。
 * 输入：x、y，均为 float16、ND 格式、2 维 Shape [N2, N1]。
 * 输出：z，与输入同 Shape、同类型。
 */
#include "register/op_def_registry.h"

namespace ops {

class AddCustom : public OpDef {
 public:
  explicit AddCustom(const char *name) : OpDef(name) {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});

    this->Input("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});

    this->Output("z")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});

    // 指定 tiling 实现注册名（与 REGISTER_OP_TILING 的算子名一致）
    this->AICore().SetTiling("AddCustom");

    // 根据实际硬件选择目标 SoC，可按需增删
    this->AICore().AddConfig("ascend910b4");
    this->AICore().AddConfig("ascend910b");
  }
};

OP_ADD(AddCustom);

}  // namespace ops
