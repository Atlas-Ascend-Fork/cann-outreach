// Host侧实现：算子原型注册、Shape/DataType推导、Tiling
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/gcd123_tiling.h"
#include "../op_kernel/tiling_key_gcd123.h"

namespace optiling {
    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        // 模板参数选择：数据类型（本算子仅支持 float16）
        const gert::Tensor *tensorSelf = context->GetRequiredInputTensor(0);
        uint32_t dtSelf = static_cast<uint32_t>(tensorSelf->GetDataType());
        ASCENDC_TPL_SEL_PARAM(context, dtSelf);

        // 获取两个输入的 4 维 shape（存储形状）
        const gert::StorageShape *selfStorage = context->GetInputShape(0);
        const gert::StorageShape *otherStorage = context->GetInputShape(1);
        const gert::Shape &selfShape = selfStorage->GetStorageShape();
        const gert::Shape &otherShape = otherStorage->GetStorageShape();

        Gcd123TilingData *tiling = context->GetTilingData<Gcd123TilingData>();
        uint64_t total = 1;
        for (int32_t i = 0; i < 4; ++i) {
            uint32_t s = static_cast<uint32_t>(selfShape.GetDim(i));
            uint32_t o = static_cast<uint32_t>(otherShape.GetDim(i));
            tiling->selfShape[i] = s;
            tiling->otherShape[i] = o;
            tiling->outShape[i] = (s > o) ? s : o;  // Broadcast 结果维取两者较大值
            total *= tiling->outShape[i];
        }
        tiling->totalLength = static_cast<uint32_t>(total);

        // 配置启动核数
        context->SetBlockDim(8);
        // 配置workspace大小
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        currentWorkspace[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        const gert::Shape *selfShape = context->GetInputShape(0);
        const gert::Shape *otherShape = context->GetInputShape(1);
        gert::Shape *outShape = context->GetOutputShape(0);

        // 仅支持 4 维输入：[N4, N3, N2, N1]
        if (selfShape->GetDimNum() != 4 || otherShape->GetDimNum() != 4) {
            return GRAPH_FAILED;
        }

        // 输出 shape 为两输入 Broadcast 后的结果
        *outShape = *selfShape;
        for (int32_t i = 0; i < 4; ++i) {
            int64_t s = selfShape->GetDim(i);
            int64_t o = otherShape->GetDim(i);
            // Broadcast 规则：每一维相等或其中一方为 1，否则推导失败
            if (s != o && s != 1 && o != 1) {
                return GRAPH_FAILED;
            }
            if (o > s) {
                outShape->SetDim(i, o);
            }
        }
        return GRAPH_SUCCESS;
    }

    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        const auto inputDataType = context->GetInputDataType(0);
        context->SetOutputDataType(0, inputDataType);
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    // 类名即算子名称（OpType）：gcd123
    class gcd123 : public OpDef {
    public:
        explicit gcd123(const char *name) : OpDef(name) {
            this->Input("self")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND});
            this->Input("other")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND});
            this->Output("out")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND});
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(gcd123);
}  // namespace ops
