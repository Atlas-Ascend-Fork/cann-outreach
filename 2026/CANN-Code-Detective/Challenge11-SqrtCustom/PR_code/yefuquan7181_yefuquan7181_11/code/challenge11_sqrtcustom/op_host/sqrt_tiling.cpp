/*!
 * \file sqrt_tiling.cpp
 * \brief Sqrt 算子 Tiling 实现
 *
 *   y = sqrt(x)，逐元素一元运算，按 AIV 核数切分 + UB 分块流水。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/sqrt_tiling_data.h"
#include "../op_kernel/sqrt_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
// 每核最少处理的元素数，低于该值不再继续切核
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
// 每元素 UB 预算：fp32 输入+输出双缓冲 (4+4)*2 = 16B；
// fp16 输入+输出双缓冲 (2+2)*2 = 8B，加 float32 升精度临时缓冲 4B，共 12B
constexpr int64_t UB_BYTES_PER_ELEM_FP32 = 16;
constexpr int64_t UB_BYTES_PER_ELEM_FP16 = 12;
// 只使用一半 UB，为框架与流水预留余量
constexpr uint64_t SQRT_UB_DIVISOR = 2;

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

static ge::graphStatus SqrtTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    SqrtTilingData* tiling = context->GetTilingData<SqrtTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 1) 输入 dtype 决定 tilingKey 与元素字节数
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    const bool isHalf = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16);

    // 2) 元素总数取自输入 shape（0 维标量按 1 个元素处理）
    int64_t totalNum = 0;
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& storageShape = EnsureNotScalar(inputShape->GetStorageShape());
    if (storageShape.GetDimNum() != 0) {
        totalNum = storageShape.GetShapeSize();
    }

    const uint64_t tilingKey = isHalf ? GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_0)
                                     : GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_1);

    // 3) 空 tensor：下发零长度 tiling，kernel 空转不搬运，避免越界读写
    if (totalNum <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 4) 多核切分：每核至少 MIN_SPLIT_THRESHOLD 个元素
    int64_t blockDim = coreNum;
    const int64_t needCores = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
    if (blockDim > needCores) {
        blockDim = needCores;
    }
    if (blockDim < 1) {
        blockDim = 1;
    }
    const int64_t blockFactor = CeilDiv(totalNum, blockDim);

    // 5) UB 分块长度：按每元素预算估算，再对齐到 UB block（32B）
    const int64_t bytesPerElem = isHalf ? UB_BYTES_PER_ELEM_FP16 : UB_BYTES_PER_ELEM_FP32;
    int64_t ubElems = static_cast<int64_t>(ubSize) / static_cast<int64_t>(SQRT_UB_DIVISOR) / bytesPerElem;
    if (ubElems < 1) {
        ubElems = 1;
    }
    const int64_t ubBlock = 32;  // UB block 固定 32B
    const int64_t elemBytes = isHalf ? 2 : TYPE_SIZE;
    int64_t alignElems = (ubBlock > 0 && elemBytes > 0) ? (ubBlock / elemBytes) : 1;
    if (alignElems < 1) {
        alignElems = 1;
    }
    ubElems = FloorAlign(ubElems, alignElems);
    if (ubElems < 1) {
        ubElems = 1;
    }
    if (ubElems > blockFactor) {
        ubElems = blockFactor;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubElems;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSqrt([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SqrtCompileInfo {};

IMPL_OP_OPTILING(Sqrt).Tiling(SqrtTilingFunc).TilingParse<SqrtCompileInfo>(TilingParseForSqrt);

} // namespace optiling
