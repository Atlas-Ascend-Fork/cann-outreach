/**
 * Gcd123 算子 OpDef 注册（Host 侧）
 *
 * 算子名：Gcd123
 *   输入：self  (float16, ND)
 *         other (float16, ND)
 *   输出：out   (float16, ND)
 *
 * 约束：self 与 other 为 4 维 [N4, N3, N2, N1]，且满足 Broadcast 关系；
 *       out Shape 为二者广播后的 Shape（由 TilingFunc 计算）。
 */
#include "register/op_def_registry.h"

namespace ge {
namespace {

bool Gcd123OpDef() {
    OpDefBuilder opDefBuilder("Gcd123");
    opDefBuilder.SetInput("self")
                   .ParamType(REQUIRED)
                   .DataType({ge::DT_FLOAT16})
                   .Format({ge::FORMAT_ND});
    opDefBuilder.SetInput("other")
                   .ParamType(REQUIRED)
                   .DataType({ge::DT_FLOAT16})
                   .Format({ge::FORMAT_ND});
    opDefBuilder.SetOutput("out")
                   .DataType({ge::DT_FLOAT16})
                   .Format({ge::FORMAT_ND});
    opDefBuilder.Build();
    return true;
}

}  // namespace

REGISTER_ABSL_CONSTRUCT(REGISTER_OP_DEF, Gcd123OpDef())

}  // namespace ge
