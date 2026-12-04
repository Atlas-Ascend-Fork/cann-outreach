/*!
 * \file square_tiling.cpp
 * \brief Square 算子 Tiling 实现
 *
 * 性能设计（Ascend 910B / arch22）：
 *   1. 多核：每核至少 MIN_BYTES_PER_CORE(4KB) 数据，避免过小 DMA 放大启动/调度开销；
 *   2. 对齐：blockFactor/ubFactor 均按 GM_ALIGN_BYTES(512B) 对齐，910B 上 512B 对齐
 *      的 GM 带宽约 100%，32B 对齐仅约 70%；
 *   3. UB：输入/输出各双缓冲共 4 份 buffer，ubFactor 取满 UB 并按 512B 对齐；
 *      同时限制单 tile 不超过 Vector 255 次 repeat，保证一次 Mul 指令算完；
 *   4. 尾块：只有全局最后一个不完整 tile 可能非 32B 对齐，Kernel 侧走 DataCopyPad，
 *      其余对齐 tile 走无 padding 的 DataCopy 快路径。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/square_tiling_data.h"
#include "../op_kernel/square_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE_FP32 = 4;
constexpr int64_t TYPE_SIZE_FP16 = 2;
// 输入、输出各一个 Queue，均为双缓冲：2 × BUFFER_NUM(=2) = 4 份 UB tile
constexpr int64_t BUFFER_TENSOR_COUNT = 4;
// UB 预留空间（字节），避免 InitBuffer 内部对齐/管理开销挤占
constexpr int64_t UB_RESERVE = 1024;
// 每核至少处理的数据量：低于 4KB 时 DMA 设置成本占比过高
constexpr int64_t MIN_BYTES_PER_CORE = 4096;
// 910B GM 最优对齐粒度：512B 对齐约 100% 带宽，256B 约 90%，32B 约 70%
constexpr int64_t GM_ALIGN_BYTES = 512;
// Vector repeat 单次处理 256B，repeatTimes 上限 255
constexpr int64_t VECTOR_REPEAT_BYTES = 256;
constexpr int64_t MAX_REPEAT_TIMES = 255;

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

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalNum, ge::DataType& dataType)
{
    // 获取输入 shape，标量按 {1} 处理，再展平为 1D 元素总数
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    totalNum = inputShapeX.GetShapeSize();

    // 逐元素算子输出 shape 应与输入一致
    auto outY = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outY);
    auto outShapeY = EnsureNotScalar(outY->GetStorageShape());
    OP_CHECK_IF(
        outShapeY.GetShapeSize() != totalNum,
        OP_LOGE(context, "Square: input/output shape mismatch: x=%ld, y=%ld", totalNum, outShapeY.GetShapeSize()),
        return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    // 与 op_host/square_def.cpp 声明保持一致：仅 float32 / float16
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
        OP_LOGE(context, "Square: unsupported dtype %d", static_cast<int32_t>(dataType)),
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

static ge::graphStatus SquareTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    int64_t totalNum;
    ge::DataType dataType;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalNum, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    SquareTilingData* tiling = context->GetTilingData<SquareTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    int64_t typeSize = (dataType == ge::DT_FLOAT16) ? TYPE_SIZE_FP16 : TYPE_SIZE_FP32;
    // 512B 对齐对应的元素数：fp32=128，fp16=256；同时满足 32B DataCopy 粒度
    int64_t alignElems = GM_ALIGN_BYTES / typeSize;

    // 1、多核切分：先按"每核至少 4KB"确定核数，再按 512B 对齐切块
    int64_t totalBytes = totalNum * typeSize;
    int64_t coreNumBySize = CeilDiv(totalBytes, MIN_BYTES_PER_CORE);
    if (coreNumBySize < 1) {
        coreNumBySize = 1;
    }
    int64_t coreLimit = (coreNumBySize < coreNum) ? coreNumBySize : coreNum;

    tiling->totalNum = totalNum;
    tiling->blockFactor = CeilAlign(CeilDiv(totalNum, coreLimit), alignElems);
    if (tiling->blockFactor < alignElems) {
        tiling->blockFactor = alignElems;
    }
    int64_t usedCoreNum = (totalNum == 0) ? 1 : CeilDiv(totalNum, tiling->blockFactor);

    // 2、UB 切分：双缓冲 4 份 buffer 尽量用满 UB，单 tile 不超过 255 次 repeat
    int64_t ubAvail = (static_cast<int64_t>(ubSize) > UB_RESERVE) ?
                          static_cast<int64_t>(ubSize) - UB_RESERVE :
                          static_cast<int64_t>(ubSize);
    int64_t ubFactor = FloorDiv(ubAvail / typeSize, BUFFER_TENSOR_COUNT);
    int64_t maxRepeatElems = MAX_REPEAT_TIMES * (VECTOR_REPEAT_BYTES / typeSize);
    if (ubFactor > maxRepeatElems) {
        ubFactor = maxRepeatElems;
    }
    ubFactor = FloorAlign(ubFactor, alignElems);
    if (ubFactor < alignElems) {
        ubFactor = alignElems;
    }
    // 每核数据不足一个 UB tile 时，按核内实际数据量缩减 buffer
    if (ubFactor > tiling->blockFactor) {
        ubFactor = tiling->blockFactor;
    }
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSquare([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SquareCompileInfo {};

IMPL_OP_OPTILING(Square).Tiling(SquareTilingFunc).TilingParse<SquareCompileInfo>(TilingParseForSquare);

} // namespace optiling