/*!
 * \file relu_tiling.cpp
 * \brief Relu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/relu_tiling_data.h"
#include "../op_kernel/relu_tiling_key.h"

namespace optiling {

// 与 op_kernel/relu.h 中的 BUFFER_NUM 保持一致（host 侧看不到该头文件）
constexpr int64_t RELU_BUFFER_NUM = 2;

static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
{
    // 获取输入 dtype。注意：schMode 取值 {0,1} 与 dtype 数值无约定关系，
    // relu.cpp 里 MODE_0 -> half 实例、MODE_1 -> float 实例，必须显式映射。
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    uint32_t schMode = (dtype == ge::DT_FLOAT) ? RELU_TPL_SCH_MODE_1 : RELU_TPL_SCH_MODE_0;
    ASCENDC_TPL_SEL_PARAM(context, schMode);

    // 输入 shape 逐维相乘得到总元素数
    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    const gert::StorageShape* x1_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1_shape);
    int64_t totalNum = 1;
    for (size_t i = 0; i < x1_shape->GetStorageShape().GetDimNum(); i++) {
        totalNum *= x1_shape->GetStorageShape().GetDim(i);
    }

    // ---- 设置 tiling 参数 ----
    // 32B 对齐所需元素数：fp32 -> 8，fp16 -> 16
    int64_t dtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(dtype));
    if (dtypeSize <= 0) { dtypeSize = 4; }
    int64_t alignElems = 32 / dtypeSize;

    // ---- 配置启动核数量 ----
    // kernel 侧 blockLength = blockFactor 是整除关系，tileLength = blockFactor / (tileNum × BUFFER_NUM)，
    // 因此要求 totalNum 能被 blockDim 整除、每核长度能被 BUFFER_NUM × 32B对齐元素数 整除。
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int64_t coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    if (coreNum <= 0) { coreNum = 1; }
    if (coreNum > totalNum) { coreNum = totalNum; }

    int64_t blockDim = 1;
    for (int64_t d = coreNum; d >= 1; --d) {
        if (totalNum % d != 0) { continue; }
        if ((totalNum / d) % (RELU_BUFFER_NUM * alignElems) != 0) { continue; }
        blockDim = d;
        break;
    }
    int64_t blockFactor = totalNum / blockDim;

    // 每核分若干块，单块控制在约 8KB 以内，同时不超过 UB 容量
    int64_t maxTileElems = 8192 / dtypeSize;
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize > 0) {
        int64_t ubLimitElems = static_cast<int64_t>(ubSize) /
                               (2 * RELU_BUFFER_NUM) / dtypeSize;
        if (ubLimitElems > 0 && ubLimitElems < maxTileElems) { maxTileElems = ubLimitElems; }
    }
    maxTileElems = maxTileElems / alignElems * alignElems;
    if (maxTileElems < alignElems) { maxTileElems = alignElems; }

    int64_t perCoreTiles = blockFactor / RELU_BUFFER_NUM;
    int64_t tileNum = (perCoreTiles + maxTileElems - 1) / maxTileElems;
    if (tileNum < 1) { tileNum = 1; }
    while ((perCoreTiles % tileNum != 0) ||
           ((perCoreTiles / tileNum) % alignElems != 0)) {
        ++tileNum;
    }
    int64_t ubFactor = perCoreTiles / tileNum;

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 配置 workspace 大小
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ReluCompileInfo {};

IMPL_OP_OPTILING(Relu).Tiling(ReluTilingFunc).TilingParse<ReluCompileInfo>(TilingParseForRelu);

} // namespace optiling