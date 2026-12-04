/*!
 * \file relu_tiling.cpp
 * \brief Relu 算子 Tiling 实现
 */

#include <algorithm>
#include <cstdint>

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
constexpr int64_t TYPE_SIZE_FP16 = 2;
constexpr int64_t TYPE_SIZE_FP32 = 4;
// 每个 AI Core 至少处理 4KB 数据，避免开核过多导致调度开销大于收益
constexpr int64_t MIN_BYTES_PER_CORE = 4096;
// 多核切分按 512 元素对齐
constexpr int64_t ELEM_ALIGN_FACTOR = 512;
// UB 切分按 256B 对齐，保证 Vector 指令效率
constexpr int64_t UB_ALIGN_BYTES = 256;
// 预留部分 UB 给框架/队列管理开销
constexpr int64_t UB_RESERVED_BYTES = 1024;
// 输入/输出两个 Queue，每个 Queue 双缓冲
constexpr int64_t QUEUE_NUM = 2;
constexpr int64_t DOUBLE_BUFFER_NUM = 2;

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

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalNum, ge::DataType& dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    // 标量 shape 视为 {1}
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    totalNum = inputShapeX.GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
        OP_LOGE(context, "Relu: unsupported dtype %d", static_cast<int32_t>(dataType)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2、获取 shape / dtype
    int64_t totalNum = 0;
    ge::DataType dataType = ge::DT_FLOAT;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalNum, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    // 3、获取 workspace 信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const int64_t typeSize = (dataType == ge::DT_FLOAT16) ? TYPE_SIZE_FP16 : TYPE_SIZE_FP32;
    tiling->totalNum = totalNum;
    tiling->blockFactor = 1;
    tiling->ubFactor = 1;

    if (totalNum == 0) {
        // 空 Tensor：仍设置 tilingKey 与 blockDim，避免后续除零
        context->SetBlockDim(1);
    } else {
        // 4、多核切分：保证每核至少 4KB 数据，blockFactor 按 512 元素对齐
        int64_t coreNumBySize = CeilDiv(totalNum * typeSize, MIN_BYTES_PER_CORE);
        int64_t usedCoreNum = std::min(coreNum, std::max<int64_t>(coreNumBySize, 1));
        int64_t blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), ELEM_ALIGN_FACTOR);
        int64_t realCoreNum = CeilDiv(totalNum, blockFactor);

        // 5、UB 切分：两个 Queue × 双缓冲 = 4 份 buffer，按 256B 对齐
        int64_t usableUbSize = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
        if (usableUbSize <= 0) {
            usableUbSize = static_cast<int64_t>(ubSize);
        }
        int64_t ubFactor = FloorDiv(usableUbSize, QUEUE_NUM * DOUBLE_BUFFER_NUM * typeSize);
        int64_t alignElem = std::max<int64_t>(UB_ALIGN_BYTES / typeSize, 1);
        ubFactor = FloorAlign(ubFactor, alignElem);
        // Maxs 单次 calCount 上限：32bit 16320，16bit 32640（255 次迭代 × 256B）
        int64_t maxCalCount = (typeSize == TYPE_SIZE_FP32) ? 16320 : 32640;
        ubFactor = std::min(ubFactor, maxCalCount);
        if (ubFactor <= 0) {
            ubFactor = 1;
        }
        if (ubFactor > blockFactor) {
            ubFactor = blockFactor;
        }

        tiling->totalNum = totalNum;
        tiling->blockFactor = blockFactor;
        tiling->ubFactor = ubFactor;
        context->SetBlockDim(realCoreNum);
    }

    // 6、根据输入 dtype 选择 tilingKey（dispatch 逻辑保持不变）
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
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
