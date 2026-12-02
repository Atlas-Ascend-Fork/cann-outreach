/*!
 * \file leakyrelu_tiling.cpp
 * \brief Leakyrelu 算子 Tiling 实现
 *
 * 小 shape（(8,2048)=16K 元素）的耗时由核启动/调度固定开销主导：
 * 按"每核至少 2048 元素"自适应启核（本 shape 即 8 核 × 2048 元素甜点配置），
 * 而非拉满全部 AIV。属性 negative_slope 经 GetAttrPointer 读取写入 tilingData 下发。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"

namespace optiling {

namespace {
// 自包含的对齐助手，避免依赖外部工具库版本差异
inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}
inline int64_t CeilAlign(int64_t val, int64_t align)
{
    return CeilDiv(val, align) * align;
}
inline int64_t FloorAlign(int64_t val, int64_t align)
{
    return val / align * align;
}

constexpr uint32_t WS_SYS_SIZE = 0U;
// 每核至少分到的元素数：小 shape 减少核数可显著降低多核启动开销
constexpr int64_t MIN_ELEM_PER_CORE = 4096;
// 属性缺省值：题目参考 α = 0.01（必选属性恒存在，防御兜底）
constexpr float DEFAULT_NEGATIVE_SLOPE = 0.01f;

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

} // namespace

static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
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

    // 总元素数（ND 逐维相乘）
    const gert::StorageShape* inShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
    int64_t totalNum = EnsureNotScalar(inShape->GetStorageShape()).GetShapeSize();
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "totalNum is 0"), return ge::GRAPH_FAILED);

    // 输入 dtype：元素宽度 / 32B 对齐基数 / tilingKey（fp16 -> mode0，float -> mode1）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    int64_t typeSize;
    uint64_t tilingKey;
    switch (inputDesc->GetDataType()) {
        case ge::DT_FLOAT16:
            typeSize = 2;
            tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_0);
            break;
        case ge::DT_BF16:
        case ge::DT_FLOAT:
            typeSize = 4;
            tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_1);
            break;
        default:
            OP_LOGE(context, "unsupported dtype");
            return ge::GRAPH_FAILED;
    }
    int64_t elemPer32B = 32 / typeSize;

    // 属性链路：negative_slope（float）读取后写入 tilingData 下发 kernel
    float negativeSlope = DEFAULT_NEGATIVE_SLOPE;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        auto slopePtr = attrs->GetAttrPointer<float>(0);
        if (slopePtr != nullptr) {
            negativeSlope = *slopePtr;
        }
    }

    LeakyreluTilingData* tiling = context->GetTilingData<LeakyreluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 多核切分：每核至少 MIN_ELEM_PER_CORE 元素再启核，尾核自动截断
    int64_t blocks = CeilDiv(totalNum, MIN_ELEM_PER_CORE);
    if (blocks < 1) {
        blocks = 1;
    }
    if (blocks > coreNum) {
        blocks = coreNum;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blocks), elemPer32B);
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);

    // 核内再按 TILE_TARGET=2048 切 tile（kernel 侧 STATIC_TILE_LENGTH 一致，双流水重叠）
    constexpr int64_t TILE_TARGET = 4096;
    int64_t tileNum = CeilDiv(blockFactor, TILE_TARGET);
    if (tileNum < 1) {
        tileNum = 1;
    }

    tiling->totalLength = static_cast<uint32_t>(totalNum);
    tiling->tileNum = static_cast<uint32_t>(tileNum);
    tiling->negativeSlope = negativeSlope;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LeakyreluCompileInfo {};

IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);

} // namespace optiling
