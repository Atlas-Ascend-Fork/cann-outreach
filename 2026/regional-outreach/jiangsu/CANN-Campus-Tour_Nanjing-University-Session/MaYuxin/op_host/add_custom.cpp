/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现：算子原型注册、Shape 推导、Tiling 实现。
 *
 * 规格：2 维 [N2, N1]，数据类型 float16，数据格式 ND。
 */
#include <cstddef>
#include <cstdint>

#include "register/op_def.h"
#include "register/op_def_util.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_base.h"
#include "tiling/platform.h"
#include "tiling/tiling_util.h"
#include "utils/log_util.h"

#include "add_custom_tiling.h"

namespace optiling {

// Tiling 常量：需与 op_kernel/add_custom.cpp 中保持一致
constexpr uint32_t BUFFER_NUM = 2;       // 双缓冲
constexpr uint32_t MAX_CORE_NUM = 48;    // 最大并行核数
constexpr uint32_t MAX_TILE_SIZE = 2048; // 单块元素数上限（控制 UB 占用）
constexpr uint32_t MIN_TILE_SIZE = 32;   // 单块元素数下限（32 对齐）
constexpr uint32_t TARGET_TILES = 8;     // 每核目标块数（流水重叠折中）

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;

    // 输入 x 的总元素数（2 维 [N2, N1] 的 N2 * N1）
    const auto &xShape = context->GetInputShape(0)->GetOriginShape();
    uint32_t totalLength = static_cast<uint32_t>(xShape.GetShapeSize());

    // 1) 选择并行核数：取 totalLength 的因子，不超过 MAX_CORE_NUM，尽量大
    uint32_t coreNum = 1;
    uint32_t maxCand = (totalLength < MAX_CORE_NUM) ? totalLength : MAX_CORE_NUM;
    for (uint32_t c = maxCand; c >= 1; --c) {
        if (totalLength % c == 0) {
            coreNum = c;
            break;
        }
    }
    uint32_t blockLength = totalLength / coreNum;  // 每核数据量

    // 2) 选择每块元素数：32 的倍数，限制在 [MIN_TILE_SIZE, min(MAX_TILE_SIZE, blockLength)]
    uint32_t tileSize = blockLength / TARGET_TILES;
    tileSize = (tileSize / MIN_TILE_SIZE) * MIN_TILE_SIZE;
    if (tileSize < MIN_TILE_SIZE) {
        tileSize = MIN_TILE_SIZE;
    }
    if (tileSize > MAX_TILE_SIZE) {
        tileSize = MAX_TILE_SIZE;
    }
    if (tileSize > blockLength) {
        tileSize = blockLength;
    }

    // 3) 每核块数（向上取整，最后一块为尾块）
    uint32_t tileNum = 1;
    if (tileSize > 0 && blockLength > 0) {
        tileNum = (blockLength + tileSize - 1) / tileSize;
    }

    tiling.set_totalLength(totalLength);
    tiling.set_coreNum(coreNum);
    tiling.set_tileSize(tileSize);
    tiling.set_tileNum(tileNum);

    // 设置并行核数（Kernel 侧通过 GetBlockIdx / GetBlockNum 获取）
    context->SetBlockDim(coreNum);

    // 序列化 Tiling 数据
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 申请 workspace（本算子无需额外 workspace）
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace != nullptr) {
        workspace[0] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ops {

// Shape 推导：输出 z 的 shape 等于输入 x 的 shape
static ge::graphStatus InferShape(gert::OpDefContext *context)
{
    auto *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto *zShape = context->GetOutputShape(0);
    if (zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 算子原型定义与注册
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 y
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 Shape 推导函数
        this->SetInferShape(InferShape);

        // 关联 Tiling 函数，并声明支持的 AI 处理器（按实际环境修改）
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

// 注册算子
OP_ADD(AddCustom);

}  // namespace ops
