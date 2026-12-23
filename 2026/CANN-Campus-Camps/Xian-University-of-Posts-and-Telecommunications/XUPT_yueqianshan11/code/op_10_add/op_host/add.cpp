// Host侧Tiling实现
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/add_tiling.h"
#include "../op_kernel/tiling_key_add.h"

namespace optiling {
    const uint32_t TILE_NUM = 8;
    const uint32_t BUFFER_NUM = 2;

    // 选择一个既能整除总长度、又能保证每片内分块对齐的核数
    static int32_t ChooseBlockDim(uint32_t totalLength, int32_t coreNum) {
        if (totalLength == 0) {
            return 1;
        }
        int32_t maxBlock = (coreNum < 1) ? 1 : coreNum;
        if (static_cast<uint32_t>(maxBlock) > totalLength) {
            maxBlock = static_cast<int32_t>(totalLength);
        }
        for (int32_t b = maxBlock; b >= 1; --b) {
            if (totalLength % static_cast<uint32_t>(b) == 0 &&
                (totalLength / static_cast<uint32_t>(b)) % (TILE_NUM * BUFFER_NUM) == 0) {
                return b;
            }
        }
        return 1;
    }

    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        // 获取平台信息
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t num_cores_aiv = platform.GetCoreNumAiv();

        // 获取算子输入信息并配置 tiling key（按数据类型区分 kernel 模板）
        const gert::Tensor *tensor_x = context->GetRequiredInputTensor(0);
        uint32_t DT_X = static_cast<uint32_t>(tensor_x->GetDataType());
        ASCENDC_TPL_SEL_PARAM(context, DT_X);

        // 计算输入总元素个数
        AddTilingData *tiling = context->GetTilingData<AddTilingData>();
        const gert::StorageShape *x_shape = context->GetInputShape(0);
        uint32_t totalLength = 1;
        for (size_t i = 0; i < x_shape->GetStorageShape().GetDimNum(); i++) {
            totalLength *= static_cast<uint32_t>(x_shape->GetStorageShape().GetDim(i));
        }

        // 填充 tiling 结构体
        tiling->totalLength = totalLength;
        tiling->tileNum = TILE_NUM;

        // 配置启动核数
        int32_t blockDim = ChooseBlockDim(totalLength, num_cores_aiv);
        context->SetBlockDim(blockDim);

        // 配置workspace大小
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        currentWorkspace[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        // 逐元素加法：输出 z 的 shape 与输入 x 完全一致
        const gert::Shape *x_shape = context->GetInputShape(0);
        gert::Shape *z_shape = context->GetOutputShape(0);
        *z_shape = *x_shape;
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        // 输出 z 的 dtype 与输入 x 保持一致
        const auto inputDataType = context->GetInputDataType(0);
        context->SetOutputDataType(0, inputDataType);
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class Add : public OpDef {
    public:
        explicit Add(const char *name) : OpDef(name) {
            this->Input("x")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("y")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("z")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(Add);
}  // namespace ops
