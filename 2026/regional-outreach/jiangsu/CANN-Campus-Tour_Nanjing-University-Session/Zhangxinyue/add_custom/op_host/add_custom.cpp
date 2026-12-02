#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;

    // 从输入 shape [N2, N1] 取元素总数（ND 连续存储，按一维扁平化处理）
    const gert::StorageShape *xShape = context->GetInputShape(0);
    uint32_t totalLength = xShape->GetStorageShape().GetShapeSize();

    // 多核切分：8 个 AI Core，blockLength 必须能被 tileLength 整除
    const uint32_t blockDim = 8;
    uint32_t blockLength = totalLength / blockDim;
    if (blockLength == 0) {
        blockLength = totalLength;
    }
    uint32_t tileLength = blockLength / 2; // 每核分 2 片，double buffering
    if (tileLength == 0) {
        tileLength = blockLength;
    }

    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(tileLength);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetSize());

    context->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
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

        this->AICore().SetTiling(optiling::TilingFunc);
        // 按实际硬件型号增删，如 ascend310b / ascend910 / ascend910b
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

} // namespace ops
