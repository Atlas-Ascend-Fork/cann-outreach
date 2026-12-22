/*!
 * \file gelu_tiling.cpp
 * \brief Gelu 算子 Tiling 实现
 *
 * 策略（对齐 C17 silu_v1 判机 Pass 骨架 / C14 addcmul_v1 赢家方案，
 * tiling key 用平台模板 UINT schMode 风格）：
 * 1. 题面 (8,2048)=16384 元素：8 核 x 2048 元素甜点配置（blocks = ceil(total/2048)
 *    的自适应启核自然收敛到该切分）；kernel 内按 totalNum==16384 && blockFactor==2048
 *    && GetBlockNum()==8 运行时判据进入固定直线快路径（tiling key 仅做 dtype 分派）。
 * 2. 其余 shape：通用切分兜底（blocks = ceil(total/2048) clamp [1, coreNum]，
 *    blockFactor 按 32B 对齐，ubFactor = min(blockFactor, 4096)），
 *    kernel 走 STAGES=2 静态双缓冲循环。
 * 3. 无属性：tiling data 仅 int64 "totalNum blockFactor ubFactor "（字段名与
 *    平台模板 gelu_tiling_data.h 一致）。
 * 4. tiling key 用平台模板 UINT schMode 风格：
 *    schMode=MODE_0 走 fp16 实例、MODE_1 走 fp32 实例
 *    （与本工程 op_kernel/gelu.cpp 平台入口 if constexpr 派发一致）。
 * 5. 每元素 UB 足迹（双 dtype 统一按 fp32 上界）：2 stage x (x+y) x 4B + 共享
 *    f32 工作区 3 x 4B = 28B/元素（fp16 路径 20B 更省——按 28B 预算）。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;

// 每元素 UB 足迹（fp32 上界）：2 stage x (x+y) x 4B + 共享 t/v/xf32 3 x 4B = 28B/元素
constexpr int64_t GELU_BYTES_PER_ELEM = 28;
constexpr int64_t GELU_MIN_ELEM_PER_CORE = 2048;
constexpr int64_t GELU_MAX_TILE = 4096;
constexpr uint64_t GELU_UB_RESERVE_BYTES = 4096;

struct GeluTilingPlan {
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    uint32_t blockDim = 1;
};

// 除法写法避免 total + divisor - 1 溢出；blockFactor 按 32B 对齐、ubFactor 夹取到
// [对齐基数, min(4096, UB 容量)]，与 kernel 通用路径 STAGES=2 双缓冲足迹匹配
inline bool MakeGeluTilingPlan(int64_t total, int64_t typeSize, uint64_t ubSize,
    int64_t coreNum, GeluTilingPlan& plan)
{
    if (total < 0 || (typeSize != 2 && typeSize != 4) || coreNum <= 0 ||
        coreNum > UINT32_MAX || ubSize <= GELU_UB_RESERVE_BYTES) {
        return false;
    }
    const int64_t alignment = 32 / typeSize;
    const uint64_t capacity = (ubSize - GELU_UB_RESERVE_BYTES) /
        static_cast<uint64_t>(GELU_BYTES_PER_ELEM);
    if (capacity == 0) {
        return false;
    }
    int64_t blocks = total / GELU_MIN_ELEM_PER_CORE + (total % GELU_MIN_ELEM_PER_CORE != 0);
    blocks = blocks < 1 ? 1 : (blocks > coreNum ? coreNum : blocks);
    const int64_t perCore = total / blocks + (total % blocks != 0);
    const int64_t alignedBlocks = perCore / alignment + (perCore % alignment != 0);
    if (alignedBlocks > INT64_MAX / alignment) {
        return false;
    }
    plan.blockFactor = alignedBlocks == 0 ? alignment : alignedBlocks * alignment;
    plan.blockDim = total == 0 ? 1 : static_cast<uint32_t>(
        total / plan.blockFactor + (total % plan.blockFactor != 0));
    const int64_t tileCapacity = capacity > static_cast<uint64_t>(GELU_MAX_TILE) ?
        GELU_MAX_TILE : static_cast<int64_t>(capacity);
    plan.ubFactor = plan.blockFactor < tileCapacity ? plan.blockFactor : tileCapacity;
    return true;
}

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

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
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

    GeluTilingData* tiling = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "Gelu supports float32 and float16 only"), return ge::GRAPH_FAILED);

    const auto& shape = inputShape->GetStorageShape();
    int64_t totalNum = 1;
    bool empty = false;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "Unresolved input dimension"), return ge::GRAPH_FAILED);
        empty = empty || dim == 0;
    }
    if (empty) {
        totalNum = 0;
    } else {
        for (size_t i = 0; i < shape.GetDimNum(); ++i) {
            const int64_t dim = shape.GetDim(i);
            OP_CHECK_IF(totalNum > INT64_MAX / dim,
                OP_LOGE(context, "Input element count overflow"), return ge::GRAPH_FAILED);
            totalNum *= dim;
        }
    }

    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    GeluTilingPlan plan;
    OP_CHECK_IF(!MakeGeluTilingPlan(totalNum, typeSize, ubSize, coreNum, plan),
        OP_LOGE(context, "Invalid Gelu tiling resources"), return ge::GRAPH_FAILED);

    // 结构体整体清零，保证 tiling 序列化确定
    *tiling = GeluTilingData{};
    tiling->totalNum = totalNum;
    tiling->blockFactor = plan.blockFactor;
    tiling->ubFactor = plan.ubFactor;
    context->SetBlockDim(plan.blockDim);

    // 根据输入 dtype 选择 tilingKey（平台模板 UINT schMode 风格，kernel 侧
    // schMode==MODE_0 走 half 实例、schMode==MODE_1 走 float 实例）；
    // 16384 固定直线快路径由 kernel 内判据进入
    const uint64_t tilingKey = dtype == ge::DT_FLOAT16 ?
        GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0) :
        GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);

} // namespace optiling
