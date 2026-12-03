/*!
 * \file relu_tiling.cpp
 * \brief Relu 算子 Tiling 实现
 *
 * 切分模型：
 *   1) 多核：先按“每核至少 4KB”估算所需核数 needCoreNum = CeilDiv(totalBits, 4KB)，
 *      再受平台 AIV 核数封顶；blockFactor 为每核元素数，向上对齐到 512 元素
 *      （fp32 = 2KB、fp16 = 1KB），保证核间 GM 偏移 32B 对齐；
 *      实际使用核数 usedCoreNum = CeilDiv(totalNum, blockFactor)。
 *   2) 核内：ubFactor 由 UB 容量反推 —— ubFactor = ubSize / (元素字节数 × buffer 份数)，
 *      再按 256B 对齐（Vector 指令最优粒度）。kernel 侧为双缓冲（2 队列 × 2 份 = 4 份）。
 *   3) 数据量不超过 MIN_SPLIT_THRESHOLD 时只开 1 个核，避免调度开销大于计算收益。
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
// 每个核至少处理的数据量（bit）：32768 bit = 4KB，低于此值开核只增加调度开销
constexpr int64_t MIN_BITS_PER_CORE = 32768;
// 多核切分：每核元素数按 512 元素对齐（fp32 2KB / fp16 1KB，均满足 32B 对齐）
constexpr int64_t ELEM_ALIGN_FACTOR = 512;
// UB 内切分：按 256B 对齐，保证 Vector 指令效率
constexpr int64_t UB_ALIGN_BYTES = 256;
// UB buffer 份数：输入队列 2 份 + 输出队列 2 份（kernel 侧 BUFFER_NUM = 2）
constexpr int64_t BUFFER_TENSOR_COUNT = 4;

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
    // 1、平台信息：UB 大小与 AIV 核数
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2、workspace（即使为 0 也要声明 slot）
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 3、输入 shape：逐元素算子，输出元素数与输入一致
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto outY = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outY);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    auto outShapeY = EnsureNotScalar(outY->GetStorageShape());
    OP_CHECK_IF(
        inputShapeX.GetShapeSize() != outShapeY.GetShapeSize(),
        OP_LOGE(context, "Relu: input/output element count mismatch: x=%ld, y=%ld",
                inputShapeX.GetShapeSize(), outShapeY.GetShapeSize()),
        return ge::GRAPH_FAILED);
    int64_t totalNum = inputShapeX.GetShapeSize();

    // 4、输入 dtype：决定元素字节数（tilingKey 分派仍在函数末尾，按 dtype 选择 schMode）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        (dataType != ge::DT_FLOAT) && (dataType != ge::DT_FLOAT16) && (dataType != ge::DT_BF16),
        OP_LOGE(context, "Relu: unsupported dtype %d", static_cast<int32_t>(dataType)),
        return ge::GRAPH_FAILED);
    const int64_t elemBytes = (dataType == ge::DT_FLOAT) ? TYPE_SIZE : (TYPE_SIZE / 2);

    // 5、设置 tiling 数据
    if (totalNum <= 0) {
        // 空 Tensor：单核启动，tiling 数据给安全默认值，kernel 侧按 blockLength <= 0 直接返回
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->ubFactor = 1;
        context->SetBlockDim(1);
    } else {
        // 多核切分：先按“每核至少 4KB”估算需要的核数，再受平台 AIV 核数封顶，
        // 避免把 KB 级数据摊给全部核（每核不足 4KB 时开核只增加调度与同步开销）
        int64_t usedCoreNum = 1;
        if (totalNum > MIN_SPLIT_THRESHOLD) {
            const int64_t totalBits = totalNum * elemBytes * 8;
            usedCoreNum = CeilDiv(totalBits, MIN_BITS_PER_CORE);
            usedCoreNum = (usedCoreNum > coreNum) ? coreNum : usedCoreNum;
        }
        const int64_t ubBlockBytes = static_cast<int64_t>(GetUbBlockSize(context));
        const int64_t ubBlockElems = (ubBlockBytes > 0 ? ubBlockBytes : 32) / elemBytes;  // 32B 对应元素数
        int64_t blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), ELEM_ALIGN_FACTOR);
        blockFactor = CeilAlign(blockFactor, ubBlockElems);  // 保证核间偏移 32B 对齐
        usedCoreNum = CeilDiv(totalNum, blockFactor);

        // 核内 UB 切分：按 UB 容量 / (元素字节数 × buffer 份数) 反推，再 256B 对齐
        const int64_t alignElems = UB_ALIGN_BYTES / elemBytes;
        int64_t maxElemNum = FloorDiv(static_cast<int64_t>(ubSize), elemBytes * BUFFER_TENSOR_COUNT);
        int64_t ubFactor = FloorAlign(maxElemNum, alignElems);
        if (ubFactor > blockFactor) {
            ubFactor = blockFactor;  // 单核数据不足一个 UB 块时按实际数据量收窄
        }
        OP_CHECK_IF(ubFactor <= 0, OP_LOGE(context, "Relu: ubFactor is 0"), return ge::GRAPH_FAILED);

        tiling->totalNum = totalNum;
        tiling->blockFactor = blockFactor;
        tiling->ubFactor = ubFactor;

        context->SetBlockDim(usedCoreNum);
    }

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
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
