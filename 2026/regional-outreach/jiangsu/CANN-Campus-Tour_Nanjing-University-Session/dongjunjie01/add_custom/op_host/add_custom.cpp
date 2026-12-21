/**
 * add_custom.cpp
 *
 * AddCustom 算子 Host 侧实现，包含：
 *  1. Tiling 实现：根据输入 shape 计算数据切分参数并序列化到 TilingData
 *  2. Shape / DataType 推导：输出 z 与输入 x 同 shape、同数据类型
 *  3. 算子原型注册：声明输入输出参数、数据类型、数据格式，并关联推导与 Tiling 函数
 *
 * 算子功能：z = x + y（逐元素加法）
 * 约束：x、y、z 均为 2 维张量（如 [N2, N1]），数据类型 float16，数据格式 ND
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"

namespace {
// 单核最大分块元素个数，需与核函数中的 TILE_LENGTH 常量保持一致
constexpr uint32_t TILE_LENGTH = 8 * 1024;
} // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 1. 获取输入 shape（2 维，如 [N2, N1]），展平得到总元素个数
    const gert::Shape *xShape = context->GetInputDesc(0)->GetShape();
    uint32_t totalLength = static_cast<uint32_t>(xShape->GetShapeSize());

    // 2. 确定核数：按物理核数上限，且保证每核至少分到 1 个元素
    uint32_t socCoreNum = static_cast<uint32_t>(ge::GetSocInfo()->GetCoreNum());
    uint32_t coreNum = (socCoreNum < totalLength) ? socCoreNum : totalLength;
    if (coreNum == 0) {
        coreNum = 1;
    }

    // 3. 计算每个核分到的元素个数（前 coreNum-1 个核为整除值，最后一个核补余数）
    uint32_t perCoreNum = (totalLength + coreNum - 1) / coreNum;
    // 按 TILE_LENGTH 对齐，避免核间负载不均衡
    perCoreNum = (perCoreNum + TILE_LENGTH - 1) / TILE_LENGTH * TILE_LENGTH;
    if (perCoreNum == 0) {
        perCoreNum = TILE_LENGTH;
    }
    // 实际核数按对齐后的 perCoreNum 反推，确保每个核处理的数据量一致
    coreNum = (totalLength + perCoreNum - 1) / perCoreNum;
    if (coreNum == 0) {
        coreNum = 1;
    }

    // 4. 计算每核上的分块个数（最后一块可能不足 TILE_LENGTH）
    uint32_t tileNum = (perCoreNum + TILE_LENGTH - 1) / TILE_LENGTH;
    if (tileNum == 0) {
        tileNum = 1;
    }

    // 5. 设置核数并序列化 TilingData
    context->SetBlockDim(coreNum);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->coreNum = coreNum;
    tiling->perCoreNum = perCoreNum;
    tiling->tileNum = tileNum;
    tiling->tileLength = TILE_LENGTH;

    // 6. 声明 workspace 大小（本算子无额外 workspace 需求）
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    // AddCustom 为逐元素运算，输出 z 的 shape 与输入 x 相同
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // 输出 z 的数据类型与输入 x 相同
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：必选，float16，ND 格式
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 y：必选，float16，ND 格式
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z：必选，float16，ND 格式
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 Shape 推导与 DataType 推导
        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);

        // 关联 Tiling 函数
        this->AICore().SetTiling(optiling::TilingFunc);

        // 注册算子支持的 AI 处理器型号
        // 说明：此处使用占位符 "ascendxxx"，实际使用时请替换为目标昇腾处理器型号，
        // 例如：AddConfig("ascend910b")、AddConfig("ascend310p") 等，
        // 并同步修改 CMakeLists.txt 中的 ASCEND_SOC_SERIES / AddConfig 配置。
        this->AICore().AddConfig("ascendxxx");
    }
};

OP_ADD(AddCustom);

} // namespace ops