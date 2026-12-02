/*!
 * \file less_equal_def.cpp
 * \brief LessEqual 算子定义
 */
#include "register/op_def_registry.h"

namespace ops {
class LessEqual : public OpDef {
public:
    explicit LessEqual(const char* name) : OpDef(name)
    {
        this->Input("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BOOL, ge::DT_BOOL})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // 与顶层 CMakeLists 默认 ASCEND_COMPUTE_UNIT（ascend910b/ascend910_93/ascend950 三者全集）保持一致：
        // kernel 侧会为上述 SoC 输出二进制，算子注册需同步补齐对应 config，
        // 否则 910_93/950 环境安装的包存在 kernel 二进制但算子未注册，功能不可用
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend950");
    }
};
OP_ADD(LessEqual);
} // namespace ops
