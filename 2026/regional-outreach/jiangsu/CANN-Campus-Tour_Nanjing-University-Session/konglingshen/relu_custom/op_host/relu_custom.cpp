/*!
 * \file relu_custom.cpp
 * \brief ReluCustom 算子 Host 侧：算子原型注册 + Tiling 实现
 *
 * 算子描述：
 *   - 一个输入 x、一个输出 y
 *   - 数据类型：float16（DT_FLOAT16）
 *   - 数据格式：ND
 *   - Shape：4 维 [N4, N3, N2, N1]
 *   - 计算：y[i] = max(0, x[i])
 */
#include "register/op_def_registry.h"
#include "../op_kernel/relu_custom_tiling.h"

namespace optiling {

// 单核同时处理的核数（blockDim）。
// 官方示例默认取 8，可保证任意昇腾平台正确运行；
// 如需充分利用全部 AIV 核提升性能，可改为平台 AIV 核数（见下方注释）。
const uint32_t BLOCK_DIM = 8;

// 每个 tile 的元素个数（1024 个元素 = 2KB，双缓冲 in/out 共 8KB，
// 远小于 UB 容量，保证任何 shape 下队列缓冲都能放下）。
const uint32_t TILE_LENGTH = 1024;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 获取 TilingData 结构体（标准 C++ 语法定义方式）
    TilingData *tiling = context->GetTilingData<TilingData>();

    // 输入为 4 维 ND 张量 [N4,N3,N2,N1]，GetShapeSize 返回各维乘积（总元素个数）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 设置启动核数（多核切分）
    context->SetBlockDim(BLOCK_DIM);
    // 如需动态获取平台 AIV 核数，可替换为（API 以所装 CANN 版本为准）：
    // platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    // uint32_t coreNum = static_cast<uint32_t>(platform.GetAicoreNum());
    // if (coreNum == 0) { coreNum = 8; }
    // context->SetBlockDim(coreNum);

    // 每核处理的数据长度（向上取整，最后一个核处理不足一个 block 的尾数）
    uint32_t coreNum = BLOCK_DIM;
    uint32_t blockLength = (totalLength + coreNum - 1) / coreNum;

    // 单 tile 元素个数（不超过单核数据长度，避免空 tile）
    uint32_t tileLength = TILE_LENGTH;
    if (tileLength > blockLength) {
        tileLength = (blockLength == 0) ? 1 : blockLength;
    }

    tiling->totalLength = totalLength;
    tiling->blockLength = blockLength;
    tiling->tileLength  = tileLength;

    // Relu 为逐元素计算，kernel 侧无需额外 workspace
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    workspaceSizes[0] = 0;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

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
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 请替换为实际的昇腾 AI 处理器型号（npu-smi info 查询，如 ascend910b / ascend310p3）
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(ReluCustom);

} // namespace ops
