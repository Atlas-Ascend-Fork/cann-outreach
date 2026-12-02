#include "register/op_def_registry.h"
#include "add_custom_tiling.h"

namespace optiling {
/**
 * 简单 Tiling 策略：
 * 按 32B 对齐切分数据，将 totalLength 均匀切到 tileNum 块，
 * 尾块元素数写入 lastBlockLength。
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;
    const gert::StorageShape *xShape = context->GetInputShape(0);
    int64_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); ++i) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }

    // float16 = 2B；对齐到 16 个元素（32B）
    constexpr uint32_t ALIGN_NUM = 16;
    uint32_t coreNum = 8; // 默认使用 8 个 AI Core，可按平台调整
    uint32_t ubLimit = 128 * 1024; // UB 可用字节数（保守值）
    uint32_t tileNum = 1;
    uint32_t blockLength = static_cast<uint32_t>(totalLength);

    if (totalLength * sizeof(uint16_t) > ubLimit) {
        tileNum = static_cast<uint32_t>((totalLength * sizeof(uint16_t) + ubLimit - 1) / ubLimit);
        blockLength = static_cast<uint32_t>((totalLength + tileNum - 1) / tileNum);
        blockLength = (blockLength + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
        tileNum = static_cast<uint32_t>((totalLength + blockLength - 1) / blockLength);
    }

    uint32_t lastBlockLength = static_cast<uint32_t>(totalLength) - (tileNum - 1) * blockLength;

    tiling.set_totalLength(static_cast<uint32_t>(totalLength));
    tiling.set_tileNum(tileNum);
    tiling.set_blockLength(blockLength);
    tiling.set_lastBlockLength(lastBlockLength);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());

    context->SetBlockDim(coreNum);
    context->SetTilingKey(0);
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
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore().SetTiling(optiling::TilingFunc);
        // 按目标平台增删，如 ascend310b / ascend910 等
        this->AICore().AddConfig("ascend910b");
    }
};

REGISTER_OP(AddCustom);
} // namespace ops
