/**
 * relu Host 侧实现
 * 包含算子注册、输入输出定义、tiling 函数注册
 */

#include "register/op_def_registry.h"
#include "register/tiling_data_base.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;
using namespace tiling;

namespace ops {

class Relu : public OpDef {
public:
    explicit Relu(const char* name) : OpDef(name)
    {
        // 定义输入输出
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // 注册 Tiling 函数
        this->SetTilingFunc(TilingFn::TilingFunc2);

        // 注册 Infershape 函数
        this->InferShape(&ReluInferShape);
    }

    // Shape 推导函数
    static ge::graphStatus ReluInferShape(const ge::Shape& x_shape, ge::Shape& z_shape)
    {
        // z 的 shape 与 x 相同
        z_shape = x_shape;
        return ge::GRAPH_SUCCESS;
    }
};

OP_ADD(Relu);

} // namespace ops