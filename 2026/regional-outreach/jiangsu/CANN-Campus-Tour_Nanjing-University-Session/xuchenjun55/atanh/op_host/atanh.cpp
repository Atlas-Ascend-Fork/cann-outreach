#include "atanh_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 32B = 16 x float16. DataCopy / vector instructions require this alignment.
constexpr uint32_t ALIGN_NUM = 16;
constexpr uint32_t MAX_CORE_NUM = 8;
// Conservative UB tile: queues + 3 fp32 tmp buffers stay well under typical 192KB UB.
constexpr uint32_t MAX_TILE_LENGTH = 2048;

static inline uint32_t AlignUp(uint32_t value, uint32_t align)
{
    if (align == 0U) {
        return value;
    }
    return (value + align - 1U) / align * align;
}

static void CalcTileInfo(uint32_t length, uint32_t tileLength, uint32_t &tileNum, uint32_t &lastTileLength)
{
    if (length == 0U || tileLength == 0U) {
        tileNum = 0U;
        lastTileLength = 0U;
        return;
    }
    tileNum = (length + tileLength - 1U) / tileLength;
    lastTileLength = length - (tileNum - 1U) * tileLength;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t totalLength =
        static_cast<uint32_t>(context->GetInputShape(0)->GetOriginShape().GetShapeSize());

    uint32_t blockDim = MAX_CORE_NUM;
    if (totalLength == 0U) {
        blockDim = 1U;
    } else if (totalLength < blockDim) {
        blockDim = totalLength;
    }

    // Split the flattened 4D length across cores; leftover elements go to the first formerNum cores.
    const uint32_t tailLength = (blockDim == 0U) ? 0U : (totalLength / blockDim);
    const uint32_t formerNum = (blockDim == 0U) ? 0U : (totalLength % blockDim);
    const uint32_t formerLength = (formerNum == 0U) ? tailLength : (tailLength + 1U);

    const uint32_t maxBlockLength = (formerNum > 0U) ? formerLength : tailLength;
    uint32_t tileLength = MAX_TILE_LENGTH;
    if (maxBlockLength < tileLength) {
        tileLength = AlignUp(maxBlockLength, ALIGN_NUM);
        if (tileLength == 0U) {
            tileLength = ALIGN_NUM;
        }
    }

    uint32_t formerTileNum = 0U;
    uint32_t formerLastTileLength = 0U;
    uint32_t tailTileNum = 0U;
    uint32_t tailLastTileLength = 0U;
    CalcTileInfo(formerLength, tileLength, formerTileNum, formerLastTileLength);
    CalcTileInfo(tailLength, tileLength, tailTileNum, tailLastTileLength);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);

    AtanhTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(tileLength);
    tiling.set_formerNum(formerNum);
    tiling.set_formerLength(formerLength);
    tiling.set_tailLength(tailLength);
    tiling.set_formerTileNum(formerTileNum);
    tiling.set_tailTileNum(tailTileNum);
    tiling.set_formerLastTileLength(formerLastTileLength);
    tiling.set_tailLastTileLength(tailLastTileLength);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Atanh : public OpDef {
public:
    explicit Atanh(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // AddConfig 取值需与编译时 ASCEND_SOC_SERIES 对应，可按实际芯片增删。
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b")
            .AddConfig("ascend910")
            .AddConfig("ascend310p");
    }
};

OP_ADD(Atanh);
}  // namespace ops
