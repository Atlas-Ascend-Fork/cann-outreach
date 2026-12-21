/*!
 * \file softmax_def.cpp
 * \brief Softmax 算子定义
 */
#include "register/op_def_registry.h"
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {
// tiling 函数定义在 softmax_tiling.cpp，通过 OpDef 的 AICore().SetTiling 绑定。
// 不使用 IMPL_OP_OPTILING：部分 CANN 版本（如 9.0）的 OP_ADD 自身也会生成
// op_impl_register_optiling_Softmax，两处同时注册会导致合并链接时符号重复定义。
ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context);
} // namespace optiling

namespace ops {
class Softmax : public OpDef {
public:
    explicit Softmax(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("dim")
            .Int();
        this->AICore().SetTiling(optiling::SoftmaxTilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(Softmax);
} // namespace ops