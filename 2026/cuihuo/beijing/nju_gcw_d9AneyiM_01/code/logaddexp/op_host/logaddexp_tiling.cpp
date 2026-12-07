/*!
 * \file logaddexp_tiling.cpp
 * \brief Logaddexp 算子 Tiling 实现
 *
 * 切分策略（与 kernel 侧的 tile 交织划分一一对应）：
 *   1. 多核切分：totalNum 按 AIV 核数均分，得到 blockFactor，并按实际用量回收空核；
 *   2. UB 切分：UB 上同时驻留 x、y、z 三块 tensor，且每块按双缓冲各占 BUFFER_NUM 份，
 *      故可用 UB 需除以 TENSOR_NUM * BUFFER_NUM 后再按 UB block 对齐，得到单 tile 上限；
 *   3. tile 大小自适应：kernel 采用 tile 交织（grid-stride）划分，tile 越小并行度越高、
 *      但 DMA 效率越低。取"每核一份"的粒度（CeilAlign(CeilDiv(totalNum, coreNum))），
 *      并受 UB 上限约束，从而在中小规模下也能用满所有核，大规模下自然退化为 UB 上限；
 *   4. tilingKey：按 dtype 选择 kernel 侧模板实例（half/bf16 -> mode 0，float -> mode 1）。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/logaddexp_tiling_data.h"
#include "../op_kernel/logaddexp_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;      // float32 单个元素字节数
constexpr int64_t BUFFER_NUM = 2;     // kernel 侧每个队列的 buffer 个数（双缓冲）
constexpr int64_t TENSOR_NUM = 3;     // UB 上同时驻留的 tensor：x、y、z

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

/*!
 * \brief 按 dtype 取单个元素的字节数，用于 UB 容量换算
 */
static inline int64_t GetTypeSize(const ge::DataType dtype)
{
    return (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) ? 2 : TYPE_SIZE;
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

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalNum, ge::DataType& dataType)
{
    // 两个输入 shape 必须一致（逐元素计算），标量统一按 {1} 处理
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    const gert::Shape& xShape = EnsureNotScalar(inputX->GetStorageShape());
    auto inputY = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputY);
    const gert::Shape& yShape = EnsureNotScalar(inputY->GetStorageShape());

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();

    totalNum = xShape.GetShapeSize();
    const int64_t yNum = yShape.GetShapeSize();
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "Logaddexp input is empty"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        totalNum != yNum,
        OP_LOGE(context, "Logaddexp requires elementwise inputs, x num %ld, y num %ld", totalNum, yNum),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
{
    // 1. 平台信息：可用 AIV 核数、UB 大小
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2. shape 与 dtype 信息
    int64_t totalNum = 0;
    ge::DataType dataType = ge::DT_FLOAT;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalNum, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    // 3. workspace：本算子无需额外 workspace
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    LogaddexpTilingData* tiling = context->GetTilingData<LogaddexpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 4. 多核切分：优先用满所有 AIV 核，再按实际用量回收空核
    tiling->totalNum = totalNum;
    tiling->blockFactor = CeilDiv(totalNum, coreNum);
    int64_t usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);

    // 5. UB 切分：x/y/z 三块 tensor 各开双缓冲，共 TENSOR_NUM * BUFFER_NUM 块
    const int64_t typeSize = GetTypeSize(dataType);
    const int64_t ubBlockBytes = static_cast<int64_t>(GetUbBlockSize(context));
    OP_CHECK_IF(
        ubBlockBytes <= 0,
        OP_LOGE(context, "ubBlockSize is %ld", ubBlockBytes),
        return ge::GRAPH_FAILED);
    // UB block（32B）换算成该 dtype 的元素个数，用于做 DMA 对齐
    const int64_t alignElems = ubBlockBytes / typeSize;
    const int64_t ubCanUse = static_cast<int64_t>(ubSize) / TENSOR_NUM;
    const int64_t ubMax = FloorAlign(FloorDiv(ubCanUse, typeSize * BUFFER_NUM), alignElems);
    OP_CHECK_IF(
        ubMax <= 0,
        OP_LOGE(context, "ubFactor is invalid, ubSize %lu, typeSize %ld", ubSize, typeSize),
        return ge::GRAPH_FAILED);

    // 6. tile 大小自适应：默认按"每核一份"取粒度（中小规模可用满核数），
    //    大规模下每核需处理多份时以上面的 UB 上限为准
    int64_t ubFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignElems);
    if (ubFactor > ubMax) {
        ubFactor = ubMax;
    }
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(usedCoreNum);

    // 7. 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_0);
    } else if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1);
    } else {
        OP_LOGE(context, "Logaddexp does not support dtype %d", static_cast<int32_t>(dataType));
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LogaddexpCompileInfo {};

IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);

} // namespace optiling
