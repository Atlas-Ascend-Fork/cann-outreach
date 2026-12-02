/**
 * \file add_custom.cpp
 * \brief AddCustom 算子 Host 侧：原型注册、Shape/DataType 推导、Tiling 实现
 *
 * 算子定义：z = x + y（逐元素加法，2D broadcast）
 *   x: [Hx, Wx]  float16  ND
 *   y: [Hy, Wy]  float16  ND
 *   z: [H, W]    float16  ND，其中 H = max(Hx, Hy)，W = max(Wx, Wy)
 *   broadcast 规则：每一维二者相等，或其中一方为 1
 *   约束：W 必须是 16 的倍数（32 字节对齐搬运）；仅支持静态 shape
 */
#include <algorithm>

#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

// 请修改为实际 AI 处理器系列（需与 CMake 的 ASCEND_SOC_SERIES 保持一致）
#ifndef ADD_CUSTOM_SOC_SERIES
#define ADD_CUSTOM_SOC_SERIES "ascend910b"
#endif

namespace optiling {
// 每个 AI Core 启用的向量核个数（Ascend 910B 每个 AI Core 有 24 个向量单元）
const uint32_t NUM_BLOCKS = 24;

/**
 * 校验 2D broadcast 兼容性，并推导输出 shape
 * @param [in]  xShape 输入 x 的 shape（2 维）
 * @param [in]  yShape 输入 y 的 shape（2 维）
 * @param [out] z0     输出 shape 第 0 维
 * @param [out] z1     输出 shape 第 1 维
 * @return true 校验通过；false 不满足算子支持的范围
 */
static bool CheckBroadcast2D(const gert::Shape &xShape, const gert::Shape &yShape, int64_t &z0, int64_t &z1)
{
    if (xShape.GetDimNum() != 2 || yShape.GetDimNum() != 2) {
        return false;
    }
    const int64_t x0 = xShape.GetDim(0);
    const int64_t x1 = xShape.GetDim(1);
    const int64_t y0 = yShape.GetDim(0);
    const int64_t y1 = yShape.GetDim(1);
    // 不支持动态 shape 与非正维度
    if (x0 <= 0 || x1 <= 0 || y0 <= 0 || y1 <= 0) {
        return false;
    }
    // broadcast 规则：每一维相等，或其中一方为 1
    if (x0 != y0 && x0 != 1 && y0 != 1) {
        return false;
    }
    if (x1 != y1 && x1 != 1 && y1 != 1) {
        return false;
    }
    z0 = std::max(x0, y0);
    z1 = std::max(x1, y1);
    // 输出连续维必须是 16 的倍数（32 字节对齐搬运要求）
    if (z1 % AddCustomTilingData::CHUNK_ELEMS != 0) {
        return false;
    }
    return true;
}

ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t z0 = 0;
    int64_t z1 = 0;
    if (!CheckBroadcast2D(*xShape, *yShape, z0, z1)) {
        return ge::GRAPH_FAILED;
    }

    context->SetSimdNumBlocks(NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->xShape0 = static_cast<uint32_t>(xShape->GetDim(0));
    tiling->xShape1 = static_cast<uint32_t>(xShape->GetDim(1));
    tiling->yShape0 = static_cast<uint32_t>(yShape->GetDim(0));
    tiling->yShape1 = static_cast<uint32_t>(yShape->GetDim(1));
    tiling->zShape0 = static_cast<uint32_t>(z0);
    tiling->zShape1 = static_cast<uint32_t>(z1);
    tiling->colBlocks =
        static_cast<uint32_t>((z1 + AddCustomTilingData::BLOCK_DIM - 1) / AddCustomTilingData::BLOCK_DIM);
    tiling->lastColCount =
        static_cast<uint32_t>(z1) - (tiling->colBlocks - 1) * AddCustomTilingData::BLOCK_DIM;
    tiling->tileNum = tiling->zShape0 * tiling->colBlocks;

    // 本算子不需要 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return GRAPH_FAILED;
    }
    int64_t z0 = 0;
    int64_t z1 = 0;
    if (!optiling::CheckBroadcast2D(*xShape, *yShape, z0, z1)) {
        return GRAPH_FAILED;
    }
    // 框架不会初始化输出 shape，先设置 DimNum
    zShape->SetDimNum(2);
    zShape->SetDim(0, z0);
    zShape->SetDim(1, z1);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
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
            .AddConfig(ADD_CUSTOM_SOC_SERIES); // 请替换为实际的昇腾 AI 处理器系列
    }
};
OP_ADD(AddCustom);
} // namespace ops
