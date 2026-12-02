/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */

#include <algorithm>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

// 本实现的切分参数：
// 核间边界与 tile 边界统一按 ALIGN_NUM 个元素对齐。fp32 下 256*4=1024B、fp16 下 256*2=512B，
// 均为 32B 的整数倍，保证每个核 / 每个 tile 的 GM 起始地址满足 DataCopyPad 的对齐要求。
constexpr int64_t ALIGN_NUM = 256;
// x / clip_value_min / clip_value_max 三条 VECIN 队列 + y 一条 VECOUT 队列，各自 BUFFER_NUM=2 双缓冲共享 UB
constexpr int64_t QUEUE_NUM = 4;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t FP16_TYPE_SIZE = 2;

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

// 三个输入 dtype 必须一致且为 float32 / float16；返回 tilingKey（对应 kernel 侧的模板实例）
static ge::graphStatus GetDtypeAndTilingKey(gert::TilingContext* context, int64_t& typeSize, uint64_t& tilingKey)
{
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    for (size_t i = 1; i < 3; ++i) {
        auto desc = context->GetInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(desc->GetDataType() != dtype,
                    OP_LOGE(context, "ClipByValue requires all inputs to have the same dtype"),
                    return ge::GRAPH_FAILED);
    }
    if (dtype == ge::DT_FLOAT16) {
        // schMode 0：kernel 侧实例化为 ClipByValue<half>
        typeSize = FP16_TYPE_SIZE;
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_FLOAT) {
        // schMode 1：kernel 侧实例化为 ClipByValue<float>
        typeSize = TYPE_SIZE;
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1);
    } else {
        OP_LOGE(context, "ClipByValue only supports float32 / float16, got dtype %d", static_cast<int>(dtype));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// shape 各维相乘得到总元素个数
static ge::graphStatus GetTotalLength(gert::TilingContext* context, int64_t& totalLength)
{
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape shape = EnsureNotScalar(xShape->GetStorageShape());
    totalLength = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "negative dim is not supported"), return ge::GRAPH_FAILED);
        totalLength *= dim;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 1. 按输入 dtype 选择 tilingKey（ASCENDC_TPL_SEL 按 key 选择 kernel 模板实例），同时得到元素字节数
    int64_t typeSize = TYPE_SIZE;
    uint64_t tilingKey = 0;
    OP_CHECK_IF(
        GetDtypeAndTilingKey(context, typeSize, tilingKey) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetDtypeAndTilingKey error"),
        return ge::GRAPH_FAILED);

    // 2. shape 各维相乘得到 totalLength
    int64_t totalLength = 0;
    OP_CHECK_IF(
        GetTotalLength(context, totalLength) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetTotalLength error"),
        return ge::GRAPH_FAILED);

    // 3. 多核切分：每核至少处理 MIN_SPLIT_THRESHOLD 个元素才启用多核，避免小 shape 空转；
    //    核边界按 ALIGN_NUM 向上对齐，blockFactor 即为每个核负责的元素个数（末核在 kernel 侧钳位）
    const int64_t usedCores = std::min<int64_t>(coreNum, std::max<int64_t>(1, totalLength / MIN_SPLIT_THRESHOLD));
    const int64_t blockLength = CeilAlign(CeilDiv(totalLength, usedCores), ALIGN_NUM);
    const int64_t blockNum = blockLength > 0 ? CeilDiv(totalLength, blockLength) : 1;

    // 4. UB 切分：4 条队列 × 双缓冲共享 UB，单 tile 最多处理 ubCapacity 个元素，且不超过本核长度
    const int64_t ubCapacity = FloorAlign(static_cast<int64_t>(ubSize) / (QUEUE_NUM * BUFFER_NUM * typeSize), ALIGN_NUM);
    int64_t ubFactor = std::min<int64_t>(blockLength, ubCapacity);
    // 空输入或极小 shape 时也保证 InitBuffer 的非零对齐尺寸
    ubFactor = std::max<int64_t>(ubFactor, ALIGN_NUM);

    tiling->totalNum = totalLength;
    tiling->blockFactor = blockLength;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockNum));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
