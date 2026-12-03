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

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台信息（UB 大小、可用 AIV 核数）
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2、声明 workspace slot（即使大小为 0 也必须调用）
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 3、获取输入 dtype 与元素总数
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dataType = inputDesc->GetDataType();

    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const int64_t totalNum = EnsureNotScalar(inputShapePtr->GetStorageShape()).GetShapeSize();

    // float16/bf16 单元素 2 字节，float32 单元素 4 字节
    const int64_t typeSize =
        (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) ? 2 : 4;

    if (totalNum <= 0) {
        // 空 Tensor：单核即可，kernel 侧会直接返回
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->ubFactor = 1;
        context->SetBlockDim(1);
    } else {
        // 4、多核切分：总元素按核数均分，blockFactor 按 UB block（32 元素）向上对齐，
        //    避免相邻核 DMA 写 GM 时越界覆盖。
        const int64_t ubBlockSize = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context));
        tiling->totalNum = totalNum;
        tiling->blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), ubBlockSize);
        int64_t usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);
        if (usedCoreNum < 1) {
            usedCoreNum = 1;
        }

        // 5、UB 切分：单输入 + 单输出、双缓冲共 4 份 tensor，
        //    ubFactor 按 256B 对齐以匹配 Vector 指令粒度。
        constexpr int64_t BUFFER_TENSOR_COUNT = 4;
        constexpr int64_t ALIGN_BYTES = 256;
        const int64_t alignFactor = ALIGN_BYTES / typeSize;
        int64_t ubFactor = FloorAlign(
            FloorDiv(static_cast<int64_t>(ubSize), typeSize * BUFFER_TENSOR_COUNT), alignFactor);
        if (ubFactor <= 0) {
            ubFactor = alignFactor;
        }
        if (ubFactor > tiling->blockFactor) {
            ubFactor = tiling->blockFactor;
        }
        tiling->ubFactor = ubFactor;

        context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    }

    // 6、根据输入 dtype 选择 tilingKey（分派逻辑保持不变）
    uint64_t tilingKey;
    if (inputDesc != nullptr &&
        (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ReluCompileInfo {};

IMPL_OP_OPTILING(Relu).Tiling(ReluTilingFunc).TilingParse<ReluCompileInfo>(TilingParseForRelu);

} // namespace optiling
