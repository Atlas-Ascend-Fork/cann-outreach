#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace ops {

constexpr uint32_t BLOCK_DIM = 8;            // 默认使用的 AI Core 数量
constexpr uint32_t TILE_NUM_DEFAULT = 1;     // 每个 Core 内部的分片数

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name) {
        // 输入 x：float16, ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 y：float16, ND
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z：float16, ND
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 推导输出 shape：z 与 x 同形（逐元素加法要求 x/y/z 同形）
        this->SetInferShape([](gert::InferShapeContext* context) -> ge::graphStatus {
            const gert::Shape* xShape = context->GetInputShape(0);
            gert::Shape* zShape = context->GetOutputShape(0);
            if (xShape == nullptr || zShape == nullptr) {
                return ge::GRAPH_FAILED;
            }
            *zShape = *xShape;
            return ge::GRAPH_SUCCESS;
        });

        // Tiling：计算元素总数并写入 TilingData
        this->SetTiling([](gert::TilingContext* context) -> ge::graphStatus {
            const gert::StorageShape* xShape = context->GetInputShape(0);
            if (xShape == nullptr) {
                return ge::GRAPH_FAILED;
            }
            uint32_t totalLength = 1;
            const gert::Shape& shape = xShape->GetStorageShape();
            for (uint32_t i = 0; i < shape.GetDimNum(); i++) {
                totalLength *= shape.GetDim(i);
            }

            AddCustomTilingData tiling;
            tiling.set_totalLength(totalLength);
            tiling.set_tileNum(TILE_NUM_DEFAULT);

            context->SetBlockDim(BLOCK_DIM);
            tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                                context->GetRawTilingData()->GetCapacity());
            return ge::GRAPH_SUCCESS;
        });

        // 注册 AI Core 上的 Kernel（Kernel 函数名：add_custom）
        this->AICore().SetTiling("add_custom");
    }
};

REGISTER_OP(AddCustom);

}  // namespace ops
