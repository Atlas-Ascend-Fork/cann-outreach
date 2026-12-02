/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * add_custom operator Host-side implementation:
 *   - Operator prototype registration: z = x + y (x, y -> z; float16; ND)
 *   - InferShape : output shape == input x shape (2-D [N2, N1])
 *   - TilingFunc : compute totalLength / tileNum and serialize into TilingData
 */

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8; // number of AI Cores used by the operator
const uint32_t TILE_NUM = 8;  // number of tiles each AI Core processes

// Tiling entry: read the input shape, fill TilingData and serialize it for the kernel
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();
    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// Shape inference: add_custom is element-wise, so the output shape equals input x's shape
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x_shape = context->GetInputShape(0);
    gert::Shape *z_shape = context->GetOutputShape(0);
    *z_shape = *x_shape;
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
// add_custom operator definition: z = x + y, float16, ND, 2-D [N2, N1]
class add_custom : public OpDef {
public:
    explicit add_custom(const char *name) : OpDef(name)
    {
        // Input x
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // Input y
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // Output z
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Bind the shape-inference function
        this->SetInferShape(ge::InferShape);

        // Bind the Tiling function and register the supported AI processors
        this->AICore().SetTiling(optiling::TilingFunc);
        // Replace with the AI processor models actually supported (query via `npu-smi info`)
        this->AICore().AddConfig("ascend910");
        this->AICore().AddConfig("ascend310p");
        this->AICore().AddConfig("ascend310b");
        this->AICore().AddConfig("ascend910b");
    }
};

// Finish operator registration (registered op name: "add_custom")
OP_ADD(add_custom);
} // namespace ops
