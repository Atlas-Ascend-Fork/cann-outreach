/**
 * @file gcd123.cpp
 * @brief gcd123 算子 Host 侧定义与注册
 *
 * 算子功能: out = gcd(self, other) 逐元素求最大公约数
 * - self, other: 4 维张量 [N4, N3, N2, N1]，float16，ND，两者满足 Broadcast 关系
 * - out: Broadcast 后的 shape，float16，ND
 */
#include "register/op_def_register.h"

#include "gcd123_tiling.h"

namespace ge {

class Gcd123 : public OpDef {
 public:
  explicit Gcd123(const char *name) : OpDef(name)
  {
    // 输入 self
    INPUT("self", ge::TensorType(ge::DT_FLOAT16))
      .ParamType(ge::PARAM_TYPE_REQUIRED)
      .Format(ge::FORMAT_ND)
      .Shape({ge::Dim(ge::DimRange::ANY, ge::DimRange::ANY),
              ge::Dim(ge::DimRange::ANY, ge::DimRange::ANY),
              ge::Dim(ge::DimRange::ANY, ge::DimRange::ANY),
              ge::Dim(ge::DimRange::ANY, ge::DimRange::ANY)});
    // 输入 other
    INPUT("other", ge::TensorType(ge::DT_FLOAT16))
      .ParamType(ge::PARAM_TYPE_REQUIRED)
      .Format(ge::FORMAT_ND)
      .Shape({ge::Dim(ge::DimRange::ANY, ge::DimRange::ANY),
              ge::Dim(ge::DimRange::ANY, ge::DimRange::ANY),
              ge::Dim(ge::DimRange::ANY, ge::DimRange::ANY),
              ge::Dim(ge::DimRange::ANY, ge::DimRange::ANY)});
    // 输出 out（shape 为 self 与 other Broadcast 后的 shape）
    OUTPUT("out", ge::TensorType(ge::DT_FLOAT16))
      .Format(ge::FORMAT_ND)
      .Shape({ge::Dim(ge::DimRange::ANY, ge::DimRange::ANY),
              ge::Dim(ge::DimRange::ANY, ge::DimRange::ANY),
              ge::Dim(ge::DimRange::ANY, ge::DimRange::ANY),
              ge::Dim(ge::DimRange::ANY, ge::DimRange::ANY)});
  }
};

REGISTER_OP(Gcd123)
  .AddInput("self")
  .AddInput("other")
  .AddOutput("out")
  .SetTiling<optiling::TilingGcd123, optiling::ComputeTilingGcd123>();

}  // namespace ge
