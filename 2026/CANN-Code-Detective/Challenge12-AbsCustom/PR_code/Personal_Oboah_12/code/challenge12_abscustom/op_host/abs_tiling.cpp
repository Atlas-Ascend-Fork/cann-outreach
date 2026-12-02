/*!
 * \file abs_tiling.cpp
 * \brief Abs 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/abs_tiling_data.h"
#include "../op_kernel/abs_tiling_key.h"

namespace optiling {

static ge::graphStatus AbsTilingFunc(gert::TilingContext* context)
{
    // 1. 读取平台信息：AI Vector 核数与 UB 容量
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "invalid coreNum %ld", coreNum), return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "invalid ubSize"), return ge::GRAPH_FAILED);

    // 2. 输入 shape 各维相乘得到总元素数
    const gert::StorageShape* storageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, storageShape);
    int64_t totalNum = 1;
    for (size_t i = 0; i < storageShape->GetStorageShape().GetDimNum(); i++) {
        totalNum *= storageShape->GetStorageShape().GetDim(i);
    }
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "invalid totalNum %ld", totalNum), return ge::GRAPH_FAILED);

    // 3. 按输入 dtype 选择模板实例（float16 -> 0，float32 -> 1），设置 tilingKey
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    if (dtype == ge::DT_FLOAT) {
        ASCENDC_TPL_SEL_PARAM(context, ABS_TPL_MODE_FP32);
    } else if (dtype == ge::DT_FLOAT16) {
        ASCENDC_TPL_SEL_PARAM(context, ABS_TPL_MODE_FP16);
    } else {
        OP_LOGE(context, "unsupported dtype %d", static_cast<int>(dtype));
        return ge::GRAPH_FAILED;
    }
    const int64_t typeSize = (dtype == ge::DT_FLOAT) ? 4 : 2;
    const int64_t alignElems = 32 / typeSize; // DataCopy 单次搬运需 32B 对齐

    // 4. 多核切分：每核元素数向上取整并按 32B 对齐，空余核不启动
    int64_t blockFactor = Ops::Base::CeilDiv(totalNum, coreNum);
    blockFactor = Ops::Base::CeilAlign(blockFactor, alignElems);
    int64_t usedCoreNum = Ops::Base::CeilDiv(totalNum, blockFactor);

    // 5. 核内切分：单块元素数不超过 UB 容量的一半（输入/输出两队列共存），按 32B 向下对齐
    int64_t ubFactor = static_cast<int64_t>(ubSize) / typeSize / 2;
    ubFactor = Ops::Base::FloorAlign(ubFactor, alignElems);
    ubFactor = std::min(ubFactor, blockFactor);
    ubFactor = std::max(ubFactor, alignElems);

    // 6. 写入 tiling 数据并配置启动核数与 workspace
    AbsTilingData* tiling = context->GetTilingData<AbsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    workspaceSizes[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAbs([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AbsCompileInfo {};

IMPL_OP_OPTILING(Abs).Tiling(AbsTilingFunc).TilingParse<AbsCompileInfo>(TilingParseForAbs);

} // namespace optiling
