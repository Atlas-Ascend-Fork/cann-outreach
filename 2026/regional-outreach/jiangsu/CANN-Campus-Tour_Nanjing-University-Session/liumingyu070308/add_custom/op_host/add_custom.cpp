// add_custom Host侧 Tiling 实现
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/add_custom_tiling.h"
#include "../op_kernel/tiling_key_add_custom.h"

namespace optiling {
    const uint32_t TILE_NUM = 8;  // 每核分块数
    const uint32_t BLOCK_DIM = 8; // 启动的 AIV 核数

    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        // 获取模板参数（数据类型）
        const gert::Tensor *tensor_x = context->GetRequiredInputTensor(0);
        uint32_t DT_X = static_cast<uint32_t>(tensor_x->GetDataType());
        ASCENDC_TPL_SEL_PARAM(context, DT_X);

        AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();

        // 输入 x 为 2 维 [N2, N1]，计算总元素数
        const gert::StorageShape *x_shape = context->GetInputShape(0);
        uint32_t n2 = x_shape->GetStorageShape().GetDim(0);
        uint32_t n1 = x_shape->GetStorageShape().GetDim(1);
        tiling->totalLength = n2 * n1;
        tiling->tileNum = TILE_NUM;

        // 配置启动核数
        context->SetBlockDim(BLOCK_DIM);
        // 配置workspace大小（本算子无需额外 workspace）
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        currentWorkspace[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        // add_custom 为逐元素算子：输出 z 的 shape 与输入 x 完全一致（2 维 [N2, N1]）
        const gert::Shape *x_shape = context->GetInputShape(0);
        if (x_shape->GetDimNum() != 2) {
            // 仅支持 2 维输入
            return GRAPH_FAILED;
        }
        gert::Shape *z_shape = context->GetOutputShape(0);
        *z_shape = *x_shape;
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        // 输出数据类型与输入 x 一致（float16）
        const auto inputDataType = context->GetInputDataType(0);
        context->SetOutputDataType(0, inputDataType);
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class AddCustom : public OpDef {
    public:
        explicit AddCustom(const char *name) : OpDef(name) {
            this->Input("x")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND});
            this->Input("y")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND});
            this->Output("z")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND});
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(AddCustom);
}  // namespace ops
