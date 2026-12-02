/**
 * @file add_custom.cpp
 * @brief add_custom 算子主机侧实现：原型注册、Shape 推导与 Tiling
 *
 * 算子定义：
 *   - 名称：AddCustom（kernel 入口：add_custom）
 *   - 公式：z = x + y（逐元素加法）
 *   - 输入：x, y —— float16，2 维 [N2, N1]，格式 ND
 *   - 输出：z   —— float16，2 维 [N2, N1]，格式 ND
 */
#include "add_custom_tiling.h"

#include "register/op_def_registry.h"

namespace ops {

// 多核与核内循环参数：需满足 (N2 * N1) 可被 BLOCK_DIM * TILE_NUM 整除
constexpr uint32_t BLOCK_DIM = 8; // 使用的 AI Core 数
constexpr uint32_t TILE_NUM = 8;  // 每核循环次数

/**
 * @brief 输出 shape 推导：z 与 x 同形 [N2, N1]
 */
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (*xShape != *yShape) {
        return ge::GRAPH_FAILED; // 逐元素加法要求 x、y 同形
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief Tiling：计算切分参数并下发，同时设置核数
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < xShape->GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(xShape->GetDim(i));
    }

    optiling::AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());

    context->SetBlockDim(BLOCK_DIM);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 算子原型注册
 */
class AddCustom : public OpDef {
public:
    AddCustom() : OpDef("AddCustom")
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({{ge::DT_FLOAT16}})
            .Format({{ge::FORMAT_ND}});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({{ge::DT_FLOAT16}})
            .Format({{ge::FORMAT_ND}});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({{ge::DT_FLOAT16}})
            .Format({{ge::FORMAT_ND}});

        this->AICore().SetTiling(TilingFunc);
    }
};

REGISTER_OP(AddCustom);

} // namespace ops
