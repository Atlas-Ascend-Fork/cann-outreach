/**
 * add_custom 算子 Host 侧实现
 *
 * 功能：对两个二维 ND 布局、float16 类型的张量 x、y 做逐元素加法，输出 z = x + y。
 *
 * 本文件包含三部分：
 *   1. TilingFunc  —— 根据输入 shape 切分数据，算出每个 AI Core 的任务量
 *   2. InferShape  —— 推导输出 shape（与输入一致）
 *   3. 算子注册     —— 声明输入输出、数据类型、数据格式，并绑定 tiling 函数
 */
#include "add_custom_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

// 每核最多同时参与计算的 AI Core 数量
constexpr uint32_t CORE_NUM = 8;
// 单次搬运的元素个数（float16 下约 2KB，便于 UB 内双缓冲）
constexpr uint32_t TILE_LENGTH = 1024;
// float16 做 32B 对齐所需的元素个数（32B / 2B = 16）
constexpr uint32_t ALIGN_NUM = 16;

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    AddCustomTilingData tiling;

    // 1. 取第一个输入的形状，展平成总元素个数
    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& shape = xShape->GetStorageShape();

    uint32_t totalLength = 1;
    for (int32_t i = 0; i < shape.GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(shape.GetDim(i));
    }

    // 2. 数据量太小的时候就只用 1 个核，避免空跑
    uint32_t coreNum = (totalLength < CORE_NUM * TILE_LENGTH) ? 1 : CORE_NUM;
    uint32_t blockLength = (totalLength + coreNum - 1) / coreNum;
    // 3. 每核负责的长度按 32B 对齐，方便搬运
    blockLength = ((blockLength + ALIGN_NUM - 1) / ALIGN_NUM) * ALIGN_NUM;

    uint32_t tileNum = (blockLength + TILE_LENGTH - 1) / TILE_LENGTH;
    uint32_t tileLength = TILE_LENGTH;
    uint32_t lastTileLength = blockLength - (tileNum - 1) * tileLength;
    if (lastTileLength == 0) {
        // 刚好整除时，最后一次与常规块等长
        lastTileLength = tileLength;
    }

    // 4. 写入 tiling 数据
    tiling.set_totalLength(totalLength);
    tiling.set_blockLength(blockLength);
    tiling.set_tileNum(tileNum);
    tiling.set_tileLength(tileLength);
    tiling.set_lastTileLength(lastTileLength);

    context->SetBlockDim(coreNum);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = 0;  // 本算子不需要 workspace
    }

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    // 逐元素加法，输出 shape 与输入 x 完全一致
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    // 输出数据类型与输入保持一致：float16
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
        // 输入 x、y：必选，float16，ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z：float16，ND
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
    }
};

OP_ADD(AddCustom);

}  // namespace ops

// 绑定 tiling 与 shape/数据类型推导
IMPL_OP_OPTILING(AddCustom)
    .Tiling(optiling::TilingFunc)
    .InferShape(ge::InferShape)
    .InferDataType(ge::InferDataType);
