/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * This file is part of add_custom operator project.
 *
 * Host-side implementation of AddCustom:
 *   - operator prototype registration (op type, input/output, tiling binding)
 *   - graph-mode shape / data type inference
 *   - host-side tiling computation
 */
#include <cstdint>
#include <cstddef>

#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// Launch 8 AI Core blocks; split the total element count into 8 tiles per block.
const uint32_t NUM_BLOCKS = 8;
const uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const uint32_t totalLength =
        static_cast<uint32_t>(context->GetInputShape(0)->GetOriginShape().GetShapeSize());
    // The kernel vector path uses 32-byte-aligned MTE2/MTE3 copies, so the total
    // element count must be divisible by NUM_BLOCKS * TILE_NUM.
    if (totalLength == 0 || (totalLength % (NUM_BLOCKS * TILE_NUM)) != 0) {
        GE_LOGE(
            "AddCustom tiling failed: total element count [%u] must be a multiple of %u.",
            totalLength, NUM_BLOCKS * TILE_NUM);
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;
    tiling->tileLength = totalLength / NUM_BLOCKS / TILE_NUM;

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b"); // must match the ASCEND_SOC_SERIES in the root CMakeLists.txt
    }
};
OP_ADD(AddCustom);
} // namespace ops
