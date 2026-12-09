/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 包含三部分：
 * 1. namespace optiling: TilingFunc 切分函数，计算 TilingData；
 * 2. namespace ge:       InferShape 图模式输出 shape 推导（z 与 x 同 shape）；
 * 3. namespace ops:      AddCustom 算子原型注册（OpDef + OP_ADD）。
 *
 * 算子规格：
 *   名称   : add_custom（OpType 注册名 AddCustom，kernel/文件名遵循小写下划线规范）
 *   功能   : z = x + y，逐元素加法
 *   输入   : x, y  float16 / ND
 *   输出   : z     float16 / ND
 *   Shape  : 2 维 [N2, N1]，x 与 y shape 必须一致
 */
#include <cstdint>

#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

// 启动的 AI Core 数量，不得超过芯片实际 AIV 核数（310p/310b/910/910b 均 >= 8）
constexpr uint32_t BLOCK_DIM = 8;
// 单个 tile 元素数上限。float16 为 2B，1024 元素 = 2KB；
// Kernel 侧 3 个队列 x 2 个双缓冲 x 2KB < 24KB，兼容 310p 的 UB 容量
constexpr uint32_t TILE_MAX = 1024;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &xOriginShape = xShape->GetOriginShape();
    // 规格约束：仅支持 2 维 shape [N2, N1]
    if (xOriginShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t totalLength = static_cast<uint32_t>(xOriginShape.GetShapeSize());

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 按“最坏核”（多分到 1 个元素的前 rem 个核）的数据量动态计算 tileNum，
    // 保证单 tile 数据量不超过 TILE_MAX，从而限制 UB 缓冲占用
    const uint32_t base = totalLength / BLOCK_DIM;
    const uint32_t rem = totalLength % BLOCK_DIM;
    const uint32_t maxCoreLen = base + (rem > 0 ? 1 : 0);
    uint32_t tileNum = (maxCoreLen + TILE_MAX - 1) / TILE_MAX;
    if (tileNum == 0) {
        tileNum = 1;
    }

    tiling->totalLength = totalLength;
    tiling->tileNum = tileNum;

    context->SetBlockDim(BLOCK_DIM);

    // 本算子为纯逐元素计算，不需要 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

// 逐元素加法：x 与 y 必须同 shape，输出 z 的 shape 与 x 相同
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const int32_t dimNum = xShape->GetDimNum();
    if (dimNum != 2 || dimNum != yShape->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (int32_t i = 0; i < dimNum; ++i) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }

    zShape->SetDimNum(dimNum);
    for (int32_t i = 0; i < dimNum; ++i) {
        zShape->SetDim(i, xShape->GetDim(i));
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

// add_custom 算子原型定义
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
        // 注册图模式下的 shape 推导函数
        this->SetInferShape(ge::InferShape);
        // 关联 Host 侧 Tiling 函数，并声明支持的 AI 处理器型号
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910")
            .AddConfig("ascend910b")
            .AddConfig("ascend310p")
            .AddConfig("ascend310b");
    }
};

// 算子原型注册
OP_ADD(AddCustom);

}  // namespace ops
