/**
 * add_custom 算子 Host 侧实现。
 * 负责 InferShape、Tiling 计算以及注册自定义算子。
 */
#include <cstring>

#include "register/op_def_registry.h"
#include "add_custom_tiling.h"

namespace add_custom_optiling {

using namespace ge;

constexpr int32_t BLOCK_DIM = 32 * 1024;
constexpr int32_t MAX_TILE_NUM = 64 * 1024 * 1024;

class AddCustomInfo {
public:
    static ge::graphStatus InferShape(gert::InferShapeContext *context)
    {
        const gert::Shape *xShape = context->GetInputShape(0);
        OP_CHECK_IF(xShape == nullptr,
                    OP_LOGE("AddCustom", "Failed to get input shape of x."),
                    return ge::GRAPH_FAILED);

        gert::Shape *zShape = context->GetOutputShape(0);
        OP_CHECK_IF(zShape == nullptr,
                    OP_LOGE("AddCustom", "Failed to get output shape of z."),
                    return ge::GRAPH_FAILED);

        OP_CHECK_IF(xShape->GetDimNum() != 2,
                    OP_LOGE("AddCustom", "x must be a 2D tensor, but got %u dims."),
                    return ge::GRAPH_FAILED);
        *zShape = *xShape;
        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus TilingParse(gert::TilingParseContext *context)
    {
        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        OP_CHECK_IF(attrs == nullptr,
                    OP_LOGE("AddCustom", "Failed to get runtime attrs."),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus TilingFunc(gert::TilingContext *context)
    {
        OP_CHECK_IF(context == nullptr,
                    OP_LOGE("AddCustom", "Failed to get tiling context."),
                    return ge::GRAPH_FAILED);

        const gert::StorageShape *xStorage = context->GetInputDesc(0)->GetStorageShape();
        OP_CHECK_IF(xStorage == nullptr,
                    OP_LOGE("AddCustom", "Failed to get storage shape of x."),
                    return ge::GRAPH_FAILED);

        uint64_t totalLength = 1;
        for (size_t i = 0; i < xStorage->GetDimNum(); i++) {
            totalLength *= xStorage->GetDim(i);
        }
        OP_CHECK_IF(totalLength == 0,
                    OP_LOGE("AddCustom", "totalLength must be greater than 0."),
                    return ge::GRAPH_FAILED);

        uint64_t tileNum = (totalLength + BLOCK_DIM - 1) / BLOCK_DIM;
        tileNum = (tileNum > MAX_TILE_NUM) ? MAX_TILE_NUM : tileNum;
        uint64_t tileLength = (totalLength + tileNum - 1) / tileNum;
        tileLength = (tileLength + BLOCK_DIM - 1) / BLOCK_DIM * BLOCK_DIM;
        uint64_t lastTileLength = totalLength - (tileNum - 1) * tileLength;

        AddCustomTilingData *tiling = context->GetRawTilingData()->GetData<AddCustomTilingData>();
        OP_CHECK_IF(tiling == nullptr,
                    OP_LOGE("AddCustom", "Failed to get tiling data."),
                    return ge::GRAPH_FAILED);

        tiling->totalLength = static_cast<uint32_t>(totalLength);
        tiling->tileNum = static_cast<uint32_t>(tileNum);
        tiling->tileLength = static_cast<uint32_t>(tileLength);
        tiling->lastTileLength = static_cast<uint32_t>(lastTileLength);

        context->SetBlockDim(static_cast<uint32_t>(tileNum));
        return ge::GRAPH_SUCCESS;
    }
};

} // namespace add_custom_optiling

// 注册算子的元信息：输入、输出、属性以及 InferShape/Tiling 回调。
REG_OP(AddCustom)
    .INPUT(x, TensorType({DT_FLOAT16}))
    .INPUT(y, TensorType({DT_FLOAT16}))
    .OUTPUT(z, TensorType({DT_FLOAT16}))
    .OP_END()
    .ATTR(add_custom::InferShape, add_custom_optiling::AddCustomInfo::InferShape)
    .ATTR(add_custom::TilingParse, add_custom_optiling::AddCustomInfo::TilingParse)
    .ATTR(add_custom::TilingFunc, add_custom_optiling::AddCustomInfo::TilingFunc);