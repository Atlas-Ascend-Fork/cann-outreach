#include <vector>
#include "add_custom_tiling.h"
#include "register/op_registry.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace optiling {

/**
 * Tiling function: compute per-core workload split for the Kernel.
 * Simple strategy: split total elements evenly over cores, former cores
 * take one more tile than tail cores.
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    auto shape = context->GetInputShape(0);
    if (shape == nullptr || shape->GetStorageShape().GetShapeElementCount() == 0) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = shape->GetStorageShape().GetShapeElementCount();

    const uint32_t tileLength = 1024;               // elements per tile per core
    uint32_t coreNum = totalLength < tileLength ? 1U : tileLength;

    AddCustomTilingData tiling;
    tiling.totalLength = totalLength;
    tiling.tileLength = tileLength;
    tiling.blockNum = coreNum;
    tiling.formerLength = totalLength / coreNum;
    tiling.tailLength = totalLength - tiling.formerLength * (coreNum - 1);

    gert::TilingData *tilingData = context->GetRawTilingData();
    if (tilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData->SetDataSize(sizeof(tiling));
    auto ret = tilingData->AppendData(&tiling, sizeof(tiling));
    if (ret == nullptr) {
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(coreNum);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {

/**
 * Host side registration of AddCustom.
 * z = x + y, shape [N2, N1], dtype float16, format ND.
 */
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

        // infer output shape as same as input x
        this->SetInferShape([](gert::InferShapeContext *context) -> ge::graphStatus {
            return SAME_SHAPE_FUNC_2IN1OUT(context, 0, 1, 0);
        });

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .SetFlag(AICORE_FLAG_PREHACK);
    }
};

REGISTER_OP(AddCustom);
}  // namespace ops
