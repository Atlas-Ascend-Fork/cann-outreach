/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 算子数学公式: z = x + y（逐元素加法）
 *   x: 2D, shape [N2, N1], float16, ND
 *   y: 2D, shape [N2, N1], float16, ND
 *   z: 2D, shape [N2, N1], float16, ND
 *
 * 本文件包含三部分:
 *   1. optiling 命名空间 —— Tiling 函数（划分各 AI Core 的数据量）
 *   2. ge     命名空间 —— InferShape / InferDataType 实现
 *   3. ops    命名空间 —— 算子原型注册（输入输出、数据类型、格式、构建目标）
 */
#include <cstddef>
#include <cstdint>

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

/// 参与计算的 AI Core 数量（不能超过目标卡实际核数，910B 为 24 核）
constexpr uint32_t NUM_BLOCKS = 8;
/// Kernel 单次处理块长度（元素个数）: 128 个 half = 256B，为一个向量单元长度
constexpr uint32_t STATIC_TILE_LENGTH = 128;
/// Kernel 侧双缓冲数量
constexpr uint32_t BUFFER_NUM = 2;

/**
 * @brief Tiling 函数: 计算并写入 Tiling 数据
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 1. 获取输入 x 的总数据量（元素个数，N2 * N1）
    uint32_t totalLength =
        static_cast<uint32_t>(context->GetInputShape(0)->GetOriginShape().GetShapeSize());

    // 2. Tiling 合法性检查: 总数据量须为 (NUM_BLOCKS * BUFFER_NUM * STATIC_TILE_LENGTH) 的整数倍
    //    即 8 * 2 * 128 = 2048 的整数倍（如 [8, 2048]、[16, 1024]、[4, 4096]）
    const uint32_t granularity = NUM_BLOCKS * BUFFER_NUM * STATIC_TILE_LENGTH;
    if (totalLength == 0 || (totalLength % granularity) != 0) {
        printf("[add_custom][Tiling] totalLength=%u is not a multiple of %u, tiling failed.\n",
               totalLength, granularity);
        return ge::GRAPH_FAILED;
    }

    // 3. 设置参与计算的核数
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 4. 计算单核分块数:
    //    每核处理 totalLength / NUM_BLOCKS 个元素，
    //    Kernel 内按 BUFFER_NUM 路流水、每块 STATIC_TILE_LENGTH 个元素迭代 tileNum * BUFFER_NUM 次
    const uint32_t blockLength = totalLength / NUM_BLOCKS;
    const uint32_t tileNum = blockLength / (BUFFER_NUM * STATIC_TILE_LENGTH);

    // 5. 写入 Tiling 数据
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = tileNum;

    // 6. 本算子不使用 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {

/**
 * @brief 形状推导: 输出 z 与输入 x 形状相同
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导: 输出 z 与输入 x 数据类型相同
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {

/**
 * @brief add_custom 算子原型定义
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x: 2D [N2, N1], float16, ND
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输入 y: 2D [N2, N1], float16, ND
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输出 z: 2D [N2, N1], float16, ND
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // 注册形状/数据类型推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 注册 Tiling 函数并声明构建目标
        // 注意: AddConfig 的取值需与顶层 CMakeLists.txt 的 ASCEND_SOC_SERIES 保持一致
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

// 注册算子原型
OP_ADD(AddCustom);
}  // namespace ops
