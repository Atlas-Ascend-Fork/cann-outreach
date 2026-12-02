/*
 * add_custom operator - host-side implementation.
 *
 * Contains:
 *   1. Tiling implementation (optiling::TilingFunc)
 *   2. Shape inference        (ge::InferShape)
 *   3. Operator prototype registration (ops::AddCustom : OpDef)
 *
 * Operator: z = x + y (element-wise addition)
 *   - x, y : float16, ND, 2-D shape [N2, N1]
 *   - z    : float16, ND, same shape as x
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t BLOCK_DIM = 8;   // number of AI cores used for the computation
const uint32_t TILE_NUM = 8;    // number of tiles per AI core

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    TilingData tiling;
    // Total number of elements of the first input (x).
    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();
    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    // Serialize the tiling data into the raw tiling buffer.
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    // This operator needs no workspace.
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// The output shape equals the shape of the input x.
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* z_shape = context->GetOutputShape(0);
    *z_shape = *x_shape;
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
        // First input: x
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // Second input: y
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // Output: z
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Bind the shape-inference function.
        this->SetInferShape(ge::InferShape);

        // Bind the Tiling function and declare the supported AI processors.
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910");
        this->AICore().AddConfig("ascend310p");
        this->AICore().AddConfig("ascend310b");
        this->AICore().AddConfig("ascend910b");
    }
};

// Register the operator.
OP_ADD(AddCustom);
} // namespace ops
