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
constexpr int64_t TYPE_SIZE_FP32 = 4;
constexpr int64_t TYPE_SIZE_FP16 = 2;
constexpr int64_t BUFFER_NUM = 2;     // 输入/输出各双缓冲
constexpr int64_t UB_RESERVE = 1024;  // UB 预留空间（字节）
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

// ==================== 性能调优参数（可按真机 profiling 做 A/B） ====================
// 910B 上 GM 连续搬运按 512B 对齐接近峰值带宽（32B 对齐约 70%）
constexpr int64_t ALIGN_BYTES = 512;
// 单个 tile 的最小字节数；低于此值 DMA 效率差，不拆小块
constexpr int64_t MIN_PIPE_TILE_BYTES = 4096;
// 每个核至少 2 个 tile（即 >=2*4KB）：单核只有 1 个 tile 时 MTE2/MTE3 无法重叠，
// 双缓冲形不成流水（nobound-02：单 tile 场景流水中性）。按此控制开核数。
constexpr int64_t MIN_BYTES_PER_CORE = 2 * MIN_PIPE_TILE_BYTES;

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
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    auto outY = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outY);
    auto outShapeY = EnsureNotScalar(outY->GetStorageShape());

    // 输入输出 shape 必须一致
    OP_CHECK_IF(
        inputShapeX.GetShapeSize() != outShapeY.GetShapeSize(),
        OP_LOGE(
            context, "Relu: input and output shape size mismatch: x=%ld, y=%ld",
            inputShapeX.GetShapeSize(), outShapeY.GetShapeSize()),
        return ge::GRAPH_FAILED);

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

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台信息（UB 大小、AI Core 核数）
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2、获取 shape、dtype 信息
    int64_t totalNum;
    ge::DataType dataType;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalNum, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    // 3、声明 workspace（即使为 0 也必须调用）
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = 1;
    tiling->ubFactor = 1;

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);

    // 空 Tensor：单核处理，避免除零；ubFactor 给 32B 对齐的最小值，避免 InitBuffer 尺寸过小
    if (totalNum <= 0) {
        tiling->ubFactor = 64;
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    // 4、多核切分：910B 上 GM 连续搬运按 512B 对齐可接近峰值带宽（32B 对齐仅约 70%），
    //    因此核间偏移按 512B 字节对齐；同时每个核至少处理 8KB（2 个 4KB tile，
    //    保证双缓冲能形成流水），避免小 tensor 开过多核导致单次 DMA 过小。
    int64_t typeSize = (dataType == ge::DT_FLOAT) ? TYPE_SIZE_FP32 : TYPE_SIZE_FP16;
    int64_t alignElem = ALIGN_BYTES / typeSize;  // 512B 对应的元素数

    int64_t workCoreNum = CeilDiv(totalNum * typeSize, MIN_BYTES_PER_CORE);
    if (workCoreNum > coreNum) {
        workCoreNum = coreNum;
    }
    if (workCoreNum < 1) {
        workCoreNum = 1;
    }

    // blockFactor * sizeof(T) 必为 512B 整数倍，保证各核 GM 起始地址 512B 对齐
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, workCoreNum), alignElem);
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);

    // 5、UB 切分：输入/输出各双缓冲，共 2*BUFFER_NUM 份 buffer，
    //    整块用满 UB（预留少量空间），并按 512B 对齐以获得最优 Vector/DMA 效率
    int64_t ubAvail = static_cast<int64_t>(ubSize) - UB_RESERVE;
    if (ubAvail < ALIGN_BYTES) {
        ubAvail = static_cast<int64_t>(ubSize);
    }
    int64_t ubFactor = FloorAlign(FloorDiv(ubAvail / typeSize, 2 * BUFFER_NUM), alignElem);
    if (ubFactor < alignElem) {
        ubFactor = alignElem;
    }

    // 单-tile 流水优化：若单核数据能一次装进 UB，则 loopCount==1，双缓冲无法形成
    // MTE2/Vector/MTE3 重叠。此时主动把每核数据拆成 2 个 tile（仍 512B 对齐、
    // 且单 tile >= MIN_PIPE_TILE_BYTES），让下一块搬入与当前块搬出并行。
    // 大 shape（blockFactor > ubFactor）本来就多 tile，不受影响；过小 shape 不拆，避免小 DMA。
    if (blockFactor <= ubFactor) {
        // 注意：Ops::Base 的 CeilDiv/CeilAlign 是单模板参数，两个实参必须同类型
        int64_t halfBlock = CeilAlign(CeilDiv(blockFactor, static_cast<int64_t>(2)), alignElem);
        if (halfBlock >= alignElem && halfBlock * typeSize >= MIN_PIPE_TILE_BYTES) {
            ubFactor = halfBlock;
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ReluCompileInfo {};

IMPL_OP_OPTILING(Relu).Tiling(ReluTilingFunc).TilingParse<ReluCompileInfo>(TilingParseForRelu);

} // namespace optiling