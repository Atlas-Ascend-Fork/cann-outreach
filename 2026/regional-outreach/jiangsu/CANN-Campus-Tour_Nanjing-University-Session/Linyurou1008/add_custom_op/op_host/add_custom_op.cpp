/**
 * add_custom operator Host-side implementation
 * Performs element-wise addition: z = x + y
 * Input shapes: [N2, N1], data type: float16, format: ND
 */

#include "add_custom_tiling.h"
#include "register/op_kernel.h"

using namespace reg;

namespace optiling {

class AddCustomOp {
public:
    AddCustomOp() {}

    /**
     * Compile the operator
     * @param compileContext: compilation context provided by framework
     */
    static ge::graphStatus CompileOp(gert::OpCompileContext& compileContext)
    {
        // Get input shape info
        auto xShape = compileContext.GetInputDesc("x").GetShape();
        auto yShape = compileContext.GetInputDesc("y").GetShape();

        // Validate shapes are 2D and match
        if (xShape.GetDimNum() != 2 || yShape.GetDimNum() != 2) {
            OP_LOGE("add_custom", "Input must be 2D tensor");
            return ge::GRAPH_FAILED;
        }

        int64_t n1 = xShape.GetDimension(1);
        int64_t n2 = xShape.GetDimension(0);
        int64_t yN1 = yShape.GetDimension(1);
        int64_t yN2 = yShape.GetDimension(0);

        if (n1 != yN1 || n2 != yN2) {
            OP_LOGE("add_custom", "Input shapes do not match: x[%ld,%ld] vs y[%ld,%ld]",
                   n2, n1, yN2, yN1);
            return ge::GRAPH_FAILED;
        }

        // Validate data type is float16
        auto xDataType = compileContext.GetInputDesc("x").GetDataType();
        if (xDataType != ge::DT_FLOAT16) {
            OP_LOGE("add_custom", "Input data type must be float16");
            return ge::GRAPH_FAILED;
        }

        // Store shape info for tiling
        OpDef& opDef = compileContext.GetOpDef();
        opDef.SetAttr("N1", n1);
        opDef.SetAttr("N2", n2);

        return ge::GRAPH_SUCCESS;
    }

    /**
     * Infer output shape and data type
     * @param inferContext: inference context provided by framework
     */
    static ge::graphStatus InferShape(gert::InferShapeContext* inferContext)
    {
        auto xShape = inferContext->GetInputShape(0);
        auto yShape = inferContext->GetInputShape(1);

        // Output shape equals input shape
        inferContext->SetOutputShape(0, xShape);

        // Output data type equals input data type (float16)
        inferContext->SetOutputDataType(0, ge::DT_FLOAT16);

        return ge::GRAPH_SUCCESS;
    }
};

/**
 * Tiling function for add_custom operator
 * @param tilingContext: tiling context provided by framework
 */
static ge::graphStatus TilingFunc(gert::TilingContext* tilingContext)
{
    // Get input shape
    auto xShape = tilingContext->GetInputDesc(0).GetShape();
    int64_t n2 = xShape.GetDimension(0);
    int64_t n1 = xShape.GetDimension(1);
    uint32_t totalElement = static_cast<uint32_t>(n2 * n1);

    // Calculate tile size
    uint32_t tileSize = CalculateTileSize(totalElement);
    uint32_t tileCount = CalculateTileCount(totalElement, tileSize);

    // Store tiling params
    AddCustomTiling* tilingData = tilingContext->GetMutableTilingData();
    tilingData->totalElement = totalElement;
    tilingData->calcLen = tileSize;
    tilingData->n1 = static_cast<uint32_t>(n1);
    tilingData->n2 = static_cast<uint32_t>(n2);

    // Set block dimension
    tilingContext->SetBlockDim(tileCount);

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

/**
 * Register the operator with the framework
 */
REGISTER_OP("add_custom")
    .Input("x: float16")
    .Input("y: float16")
    .Output("z: float16")
    .SetShapeFn([](shape_inference::InferenceContext* c) {
        shape_inference::ShapeHandle xShape;
        TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 2, &xShape));
        TF_RETURN_IF_ERROR(c->WithRank(c->input(1), 2, &xShape));
        c->set_output(0, xShape);
        return Status();
    })
    .SetTilingFunc(optiling::TilingFunc)
    .SetKernel(op_kernel::AddCustomKernel);