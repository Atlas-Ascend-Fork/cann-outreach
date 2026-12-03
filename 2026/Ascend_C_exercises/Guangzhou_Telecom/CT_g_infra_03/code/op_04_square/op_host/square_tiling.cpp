/*!
 * \file square_tiling.cpp
 * \brief Square 算子 Tiling 实现（y = x * x，逐元素）
 *
 * 切分模型（按阶段成本模型推导）：
 *   逐元素算子的下界是 2N 个元素的 GM 搬运（读 N + 写 N），计算量 N 次乘法可忽略，
 *   因此唯一可调的是「每个核搬多少、每个 tile 搬多少」：
 *
 *   1) 多核：blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), 32B/elemBytes)。
 *      只做 MTE 最小粒度（32B）对齐，不做 512 元素这类额外放大 —— 用足核数，
 *      每核数据量最小。对齐后 usedCoreNum = CeilDiv(totalNum, blockFactor) ≤ coreNum
 *      自动成立（因为 blockFactor ≥ CeilDiv(totalNum, coreNum)）。
 *      单核耗时 ≈ DMA 固定延迟 L + 每核字节 / 单核带宽，L 由核数并行摊薄，
 *      所以核数越多越好，直到每核数据量小到 L 主导为止（本 shape 已经到该点）。
 *
 *   2) 核内：ubFactor 直接取 UB 预算允许的最大值
 *      ubFactor = FloorAlign(ubSize / (elemBytes × buffer 份数), 256B/elemBytes)，
 *      再受三个约束收窄：① 不超过本核数据量 blockFactor（再多也没用，且白占 UB）；
 *      ② 不超过单次 count 式调用的 255 repeat 上限（arch22 不触发，更大 UB 的芯片才触发）；
 *      ③ 不小于一个 32B 块（保证 buffer 尺寸与 tile 长度都 32B 对齐）。
 *      tile 数 loopCount = CeilDiv(blockFactor, ubFactor)，取到最小值即 DMA 指令数最少。
 *
 *   3) 双缓冲：kernel 侧 BUFFER_NUM = 2，故 UB 按 2 队列 × 2 份 = 4 份预算。
 *      loopCount ≥ 2 时 MTE2 / VEC / MTE3 三级重叠；loopCount = 1 时（本判分 shape）
 *      流水不参与，kernel 退化为「读 → 算 → 写」三段，此时唯一的优化空间是
 *      去掉每 tile 的冗余标量运算（已由 kernel 侧预计算 + 末块剥离实现）。
 *
 *   4) 数据量不超过 MIN_SPLIT_THRESHOLD 时只开 1 个核，避免为几 KB 数据拉起整个核阵列。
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
constexpr int64_t FLOAT32_BYTES = 4;
constexpr int64_t FLOAT16_BYTES = 2;
// MTE 搬运最小粒度：32B（arch22 / arch35 一致），核间与核内切分都对齐到它
constexpr int64_t MTE_BLOCK_BYTES = 32;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
// UB 内切分：按 256B 对齐，保证 Vector 指令整 repeat 执行
constexpr int64_t UB_ALIGN_BYTES = 256;
// UB buffer 份数：输入队列 2 份 + 输出队列 2 份（kernel 侧 BUFFER_NUM = 2）
constexpr int64_t BUFFER_TENSOR_COUNT = 4;
// UB 预留：TQue 管理信息与 arch35 上的额外对齐余量，避免满额分配在部分芯片上失败
constexpr int64_t UB_RESERVED_BYTES = 8192;
// 单次 repeat 处理的字节数，以及 repeat 次数上限（Vector repeatTime 为 uint8_t）
constexpr int64_t BYTES_PER_REPEAT = 256;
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
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is %ld", coreNum), return ge::GRAPH_FAILED);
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

static ge::graphStatus SquareTilingFunc(gert::TilingContext* context)
{
    // 1、平台信息：UB 大小与 AIV 核数
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2、workspace（即使为 0 也要声明 slot）
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    SquareTilingData* tiling = context->GetTilingData<SquareTilingData>();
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
        OP_LOGE(context, "Square: element count mismatch: x=%ld, y=%ld",
                inputShapeX.GetShapeSize(), outShapeY.GetShapeSize()),
        return ge::GRAPH_FAILED);
    const int64_t totalNum = inputShapeX.GetShapeSize();

    // 4、输入 dtype：决定元素字节数（tilingKey 分派仍在函数末尾，按 dtype 选择 schMode）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        (dataType != ge::DT_FLOAT) && (dataType != ge::DT_FLOAT16),
        OP_LOGE(context, "Square: unsupported dtype %d", static_cast<int32_t>(dataType)),
        return ge::GRAPH_FAILED);
    const int64_t elemBytes = (dataType == ge::DT_FLOAT) ? FLOAT32_BYTES : FLOAT16_BYTES;

    // 5、设置 tiling 数据
    if (totalNum <= 0) {
        // 空 Tensor：单核启动，tiling 数据给安全默认值，kernel 侧按 blockLength <= 0 直接返回
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->ubFactor = 1;
        context->SetBlockDim(1);
    } else {
        // 5.1 核间切分：32B（MTE 最小粒度）对齐，用足核数
        const int64_t blockElems = MTE_BLOCK_BYTES / elemBytes;  // 一个 32B 块的元素数
        const int64_t coreCandidate = (totalNum <= MIN_SPLIT_THRESHOLD) ? 1 : coreNum;
        int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreCandidate), blockElems);
        OP_CHECK_IF(blockFactor <= 0, OP_LOGE(context, "Square: blockFactor is 0"), return ge::GRAPH_FAILED);
        // blockFactor ≥ CeilDiv(totalNum, coreNum) ⇒ usedCoreNum ≤ coreNum 恒成立；
        // 若破坏说明切分算式被改坏，宁可显式失败也不静默丢数据
        const int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
        OP_CHECK_IF(
            usedCoreNum > coreNum,
            OP_LOGE(context, "Square: usedCoreNum %ld exceeds coreNum %ld", usedCoreNum, coreNum),
            return ge::GRAPH_FAILED);

        // 5.2 核内 UB 切分：ubFactor 取 UB 预算允许的最大值（4 份 buffer：x×2 + y×2）
        const int64_t alignElems = UB_ALIGN_BYTES / elemBytes;
        const int64_t maxElemsPerCall = MAX_REPEAT_TIMES * (BYTES_PER_REPEAT / elemBytes);  // 255 repeat 上限
        const int64_t ubBudget = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
        OP_CHECK_IF(ubBudget <= 0, OP_LOGE(context, "Square: ubSize %lu too small", ubSize), return ge::GRAPH_FAILED);
        int64_t ubFactor = FloorAlign(FloorDiv(ubBudget, elemBytes * BUFFER_TENSOR_COUNT), alignElems);
        if (ubFactor > maxElemsPerCall) {
            ubFactor = maxElemsPerCall;  // 仅 UB 更大的芯片会触发，arch22（192KB）不触发
        }
        if (ubFactor > blockFactor) {
            ubFactor = blockFactor;  // 超过本核实际数据量没有意义，收窄以省 UB
        }
        // 兜底：buffer 尺寸必须 32B 对齐，否则 InitBuffer / MTE 行为未定义
        ubFactor = FloorAlign(ubFactor, blockElems);
        OP_CHECK_IF(ubFactor <= 0, OP_LOGE(context, "Square: ubFactor is 0"), return ge::GRAPH_FAILED);

        tiling->totalNum = totalNum;
        tiling->blockFactor = blockFactor;
        tiling->ubFactor = ubFactor;

        context->SetBlockDim(usedCoreNum);
    }

    // 6、根据输入 dtype 选择 tilingKey（分派规则保持模板原样）
    uint64_t tilingKey;
    if (dataType == ge::DT_FLOAT16) {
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
