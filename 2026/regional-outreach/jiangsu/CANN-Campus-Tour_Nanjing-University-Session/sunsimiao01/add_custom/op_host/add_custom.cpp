/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-Open-Software-License-2.0
 *
 * add_custom host side: operator prototype registration, shape / dtype
 * inference and tiling. Built into a custom operator package on NPU via
 * the AscendC op-build framework (msopgen / opbuild).
 */
#include <cstring>

#include "register/op_def_registry.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "add_custom_tiling.h"

namespace optiling {
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t TILE_LENGTH = 128; // 256 B aligned for float16
constexpr uint32_t BLOCK_DIM = 8;     // AI Cores used (Ascend910B1)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    uint32_t totalLength =
        static_cast<uint32_t>(context->GetInputShape(0)->GetStorageShape().GetShapeSize());

    // Per-core length must be a multiple of BUFFER_NUM * TILE_LENGTH so every
    // tile is full and 256 B aligned. Sample shapes such as [8, 2048] satisfy this.
    uint32_t blockLength = totalLength / BLOCK_DIM;
    uint32_t tileNum = blockLength / (TILE_LENGTH * BUFFER_NUM);

    context->SetBlockDim(BLOCK_DIM);
    context->SetTilingKey(0);

    AddCustomTilingData tilingData{totalLength, tileNum};
    auto raw = context->GetRawTilingData();
    std::memcpy(raw->GetData(), &tilingData, sizeof(tilingData));
    raw->SetDataSize(sizeof(tilingData));
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const auto xShape = context->GetInputShape(0);
    auto zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
} // namespace ge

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

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
} // namespace ops