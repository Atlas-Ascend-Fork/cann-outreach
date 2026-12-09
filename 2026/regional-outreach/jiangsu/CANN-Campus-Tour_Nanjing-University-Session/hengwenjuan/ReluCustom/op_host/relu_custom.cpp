/*!
 * \file relu_custom.cpp
 * \brief Relu 算子 Host 侧实现：算子原型注册、Shape 推导、Tiling
 *
 * 算子: ReluCustom, y = max(0, x)，逐元素计算
 * 输入 x: 4D [N4, N3, N2, N1], ND 格式, float16
 * 输出 y: 与 x 同 shape、同 dtype
 */
#include <cstddef>
#include <cstdint>

#include "tiling.h"
#include "register/op_def_registry.h"
#include "relu_custom_tiling.h"

namespace optiling {

constexpr uint32_t NUM_BLOCKS = 8;    // 启动 AI Core 数量
constexpr uint32_t TILE_CAP = 32768;  // 单 Tile 最大元素数（64KB, half）
constexpr uint32_t VEC_SIZE = 32;     // 一个向量含 half 元素个数（512bit）

static ge::graphStatus ReluTilingFunc(gert::TilingContext *context)
{
    ReluCustomTilingData *tiling = context->GetTilingData<ReluCustomTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 4D [N4, N3, N2, N1] ND 格式：各维相乘得到总元素数
    uint64_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    uint64_t mainLen = totalLength / VEC_SIZE * VEC_SIZE;  // 向量化对齐长度（32 的倍数）
    uint64_t tailLen = totalLength % VEC_SIZE;             // 尾部元素数（< 32）

    // 按核切分：每块向上取整并取 32 的倍数，保证 Tile 边界对齐
    uint64_t blockLen = (mainLen + NUM_BLOCKS - 1) / NUM_BLOCKS;
    blockLen = (blockLen + VEC_SIZE - 1) / VEC_SIZE * VEC_SIZE;
    uint64_t tileLength = blockLen < TILE_CAP ? blockLen : TILE_CAP;

    tiling->totalLength = static_cast<uint32_t>(totalLength);
    tiling->mainLen = static_cast<uint32_t>(mainLen);
    tiling->tailLen = static_cast<uint32_t>(tailLen);
    tiling->blockLen = static_cast<uint32_t>(blockLen);
    tiling->tileLength = static_cast<uint32_t>(tileLength);
    tiling->numBlocks = NUM_BLOCKS;

    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 本算子无需 workspace
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static ge::graphStatus ReluInferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 输出 shape = 输入 shape
    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class ReluCustom : public OpDef {
public:
    explicit ReluCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::ReluInferShape);
        this->AICore()
            .SetTiling(optiling::ReluTilingFunc)
            .AddConfig("ascend910b")
            .AddConfig("ascend310p");
    }
};

OP_ADD(ReluCustom);

} // namespace ops
