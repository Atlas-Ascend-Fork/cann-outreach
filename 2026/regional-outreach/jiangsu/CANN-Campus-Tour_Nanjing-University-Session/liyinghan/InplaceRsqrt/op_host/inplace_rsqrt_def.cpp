/*!
 * \file inplace_rsqrt_def.cpp
 * \brief InplaceRsqrt 算子原型定义（OpDef）
 *
 * 原位算子：只有一个张量 self，既是输入也是输出（输出与输入同址）。
 * 支持 float16 / ND，4 维 Shape，如 [N4, N3, N2, N1]。
 */
#include "register/op_def_registry.h"

namespace ops {

class InplaceRsqrt : public OpDef {
public:
    explicit InplaceRsqrt(const char *name) : OpDef(name)
    {
        // 输入 self：in-place 的读写对象
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // 输出 self：与输入同址，计算完成后原地址内容即结果
        this->Output("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // AI Core 编译配置
        OpAICoreConfig aicoreConfig;
        aicoreConfig
            .DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "inplace_rsqrt");   // kernel 入口文件名
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
    }
};

OP_ADD(InplaceRsqrt);

}  // namespace ops
