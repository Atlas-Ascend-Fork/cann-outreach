/*!
 * \file atanh_def.cpp
 * \brief atanh 算子定义（float16 / ND / 四维）
 *
 * 算子规格：
 *   - 算子名：Atanh（kernel 函数名 atanh）
 *   - 输入 x：1 个，4 维 [N4, N3, N2, N1]，float16，FORMAT_ND
 *   - 输出 y：1 个，与输入同 shape，float16，FORMAT_ND
 *   - 计算式：y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
 */
#include "register/op_def_registry.h"

namespace ops {
class Atanh : public OpDef {
public:
    explicit Atanh(const char* name) : OpDef(name)
    {
        // 输入 x：必选，float16，ND 格式
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        // 输出 y：必选，float16，ND 格式（逐元素算子，与输入一致）
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // 注册支持的芯片型号（910B）；如需其他芯片，请在此追加，
        // 并在 build.sh 的 COMPUTE_UNIT / 顶层 CMakeLists 的 ASCEND_COMPUTE_UNIT 同步
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(Atanh);
} // namespace ops
