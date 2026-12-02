/**
 * add_custom 算子 —— Host 侧实现
 *
 * 包含：
 *   - TilingFunc：根据输入 shape 计算 Tiling 参数，写入 AddCustomTilingData
 *   - InferShape / InferDataType：输出 shape / 数据类型推导
 *
 * 说明：算子原型的完整注册（OpDefProto）由算子开发平台自动生成；
 * 本文件中的 InferShape / InferDataType / ops 常量与平台模板保持一致，
 * 若本地 CANN 版本模板存在差异，以平台生成文件为准。
 */
#include "register/op_def_registry.h"
#include "../op_kernel/add_custom_tiling.h"

#include <cstdint>

namespace optiling {

constexpr uint32_t MAX_BLOCK_NUM = 24;  // 最大并行核数（可按实际芯片能力调整）
constexpr uint32_t TILE_LENGTH = 256;   // 每 tile 元素数，必须与 Kernel 侧保持一致

/**
 * Tiling 函数：由框架在图编译阶段调用
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 1. 获取输入 x 的 shape（[N2, N1]），计算总元素数
    uint64_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    if (totalLength == 0 || totalLength > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLen = static_cast<uint32_t>(totalLength);

    // 2. 确定并行核数：每核至少处理一个 tile（TILE_LENGTH 个元素）
    uint32_t blockNum = (totalLen + TILE_LENGTH - 1) / TILE_LENGTH;
    if (blockNum > MAX_BLOCK_NUM) {
        blockNum = MAX_BLOCK_NUM;
    }

    // 3. 每核元素数与最后一个核的余量
    uint32_t numPerCore = totalLen / blockNum;
    uint32_t tailNumLastCore = totalLen - numPerCore * (blockNum - 1);

    // 4. 设置并行核数
    context->SetSimdNumBlocks(blockNum);

    // 5. 写入 Tiling 数据
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLen;
    tiling->blockNum = blockNum;
    tiling->numPerCore = numPerCore;
    tiling->tailNumLastCore = tailNumLastCore;

    // 6. 本算子不需要额外 workspace
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

/**
 * 输出 shape 推导：z 的 shape 与输入 x 相同 [N2, N1]
 */
ge::graphStatus InferShape(const ge::SingleInputList &inputs, ge::SingleOutputList &outputs)
{
    auto shape = inputs[0]->GetOriginShape();
    outputs[0]->SetOriginShape(shape);
    return ge::GRAPH_SUCCESS;
}

/**
 * 输出数据类型推导：z 与输入 x 相同（float16）
 */
ge::graphStatus InferDataType(const ge::SingleInputList &inputs, ge::SingleOutputList &outputs)
{
    auto dtype = inputs[0]->GetDataTypeID();
    outputs[0]->SetDataType(dtype);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

const char *ADD_CUSTOM = "AddCustom";
constexpr int ADD_CUSTOM_INPUTS = 2;
constexpr int ADD_CUSTOM_OUTPUTS = 1;

}  // namespace ops
