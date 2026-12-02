#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

using namespace ge;
namespace optiling {
constexpr uint32_t BLOCK_DIM = 8;   // 默认使用 8 个核
constexpr uint32_t TILE_NUM = 8;    // 每个核内部循环分片数

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 2 维 shape [N2, N1]
    uint32_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }

    AddCustomTilingData tilingData;
    tilingData.totalLength = totalLength;
    tilingData.tileNum = TILE_NUM;

    context->SetBlockDim(BLOCK_DIM);
    gert::Tiling *tiling = context->GetRawTilingData();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->SetDataSize(sizeof(tilingData));
    errno_t ret = memcpy_s(tiling->GetData(), tiling->GetDataSize(), &tilingData, sizeof(tilingData));
    if (ret != EOK) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
class AddCustom : public OpDef {
public:
    AddCustom(const char *name) : OpDef(name)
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
        this->Attr("core_type").Int(0);
        this->AICore().SetTiling(optiling::TilingFunc);
    }
};
OP_ADD(AddCustom);
} // namespace ops
