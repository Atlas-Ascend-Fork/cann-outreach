#include "atanh2_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace ops {

constexpr uint32_t BLOCK_DIM = 8; // number of AI Cores
constexpr uint32_t TILE_NUM = 8;  // tiles per AI Core

// tiling function: compute total length from input shape, set blockDim and tiling data
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    auto shape = context->GetInputShape(0);
    ASSERT(shape != nullptr && "input shape is null");

    // 4-D shape [N4, N3, N2, N1], elementwise op: only total length matters
    uint32_t totalLength = 1;
    for (auto dim : shape->GetAllDim()) {
        totalLength *= static_cast<uint32_t>(dim);
    }

    context->SetBlockDim(BLOCK_DIM);

    Atanh2TilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

// op definition: Atanh2, one input x, one output y, fp16, ND
class Atanh2 : public OpDef {
public:
    Atanh2(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Attr("core_type").AttrType(OPTIONAL).Int(0);
        this->AICore().SetTiling(TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Atanh2);

} // namespace ops
