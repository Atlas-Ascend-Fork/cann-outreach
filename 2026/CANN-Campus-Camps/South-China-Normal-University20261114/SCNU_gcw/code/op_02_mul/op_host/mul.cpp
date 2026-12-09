// Host侧Tiling实现
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"

#include <algorithm>

#include "../op_kernel/mul_tiling.h"
#include "../op_kernel/tiling_key_mul.h"

namespace optiling {
    constexpr int64_t kTileSize = 128;

    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        // 示例: 获取平台信息
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t num_cores_aiv = platform.GetCoreNumAiv();
        uint64_t ub_size;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
        // 示例: 获取算子输入数组信息
        const gert::Tensor* tensor_x = context->GetRequiredInputTensor(0);
        const gert::Tensor* tensor_y = context->GetRequiredInputTensor(1);
        if (tensor_x == nullptr || tensor_y == nullptr) {
            OP_LOGE("Mul", "input tensor is null");
            return ge::GRAPH_FAILED;
        }
        ge::DataType dtype_x = tensor_x->GetDataType(); // 获取数据类型
        ge::DataType dtype_y = tensor_y->GetDataType();
        if (dtype_x != dtype_y) {
            OP_LOGE("Mul", "dtype of x and y must be the same");
            return ge::GRAPH_FAILED;
        }
        int dtype_size_x = ge::GetSizeByDataType(dtype_x); // 获取数据类型的字长
        int64_t length_x = tensor_x->GetShapeSize(); // 获取元素个数
        int64_t length_y = tensor_y->GetShapeSize();
        int64_t size_x = tensor_x->GetSize(); // 获取内存大小
        if (length_x <= 0 || length_x != length_y) {
            OP_LOGE("Mul", "shape size of x and y must be the same and positive");
            return ge::GRAPH_FAILED;
        }
        if (size_x <= 0 || length_x > size_x / static_cast<int64_t>(dtype_size_x)) {
            OP_LOGE("Mul", "invalid tensor size");
            return ge::GRAPH_FAILED;
        }
        // 示例: 配置tiling key, 从而实现kernel侧不同数据类型/算法的区分
        uint32_t DT_X = static_cast<uint32_t>(dtype_x);
        ASCENDC_TPL_SEL_PARAM(context, DT_X);
        // 示例: 计算tiling方案并填充tiling结构体
        MulTilingData* tiling = context->GetTilingData<MulTilingData>();
        tiling->length = length_x;
        // 配置启动核数，不超过实际 tile 数，避免空核
        if (num_cores_aiv <= 0) {
            OP_LOGE("Mul", "invalid aiv core num");
            return ge::GRAPH_FAILED;
        }
        int64_t tile_num = (length_x + kTileSize - 1) / kTileSize;
        context->SetBlockDim(static_cast<uint32_t>(std::min<int64_t>(num_cores_aiv, tile_num)));
        // 配置workspace大小
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        currentWorkspace[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        const auto* x = context->GetInputShape(0);
        auto* z = context->GetOutputShape(0);
        if (x == nullptr || z == nullptr) return GRAPH_FAILED;
        *z = *x;
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        const auto input_dtype = context->GetInputDataType(0);
        context->SetOutputDataType(0, input_dtype);
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class Mul : public OpDef {
    public:
        explicit Mul(const char *name) : OpDef(name) {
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
    OP_ADD(Mul);
}  // namespace ops
