/*!
 * \file square_tiling.cpp
 * \brief Square 算子 Tiling 实现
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
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t HALF_TYPE_SIZE = 2;
// 双缓冲阈值：数据量大于此值时启用双缓冲
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
// 多核切分元素对齐因子（512 元素；DMA 高效对齐粒度，910B 实测优于 32B 对齐约 30%）
constexpr int64_t ELEM_ALIGN_FACTOR = 512;
// 每核至少 4KB 数据，低于此不开核（DMA 效率拐点）
constexpr int64_t MIN_BYTES_PER_CORE = 4096;
// 双缓冲时 UB tensor 数量：输入 x 2 份 + 输出 y 2 份 = 4（同址连乘，源操作数复用 x 的 buffer）
constexpr int64_t DOUBLE_BUF_TENSOR_COUNT = 4;
// 单缓冲时 UB tensor 数量：输入 x 1 份 + 输出 y 1 份 = 2
constexpr int64_t SINGLE_BUF_TENSOR_COUNT = 2;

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

static ge::graphStatus GetShapeInfo(gert::TilingContext* context, int64_t& totalNum, ge::DataType& dataType,
                                    int64_t& typeSize)
{
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    // 如果输入 shape 是标量，转换为 {1}，否则保持原 shape 不变
    auto inputShape = EnsureNotScalar(inputShapePtr->GetStorageShape());
    totalNum = inputShape.GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    OP_CHECK_IF(
        supportedDtype.count(dataType) == 0,
        OP_LOGE(context, "Square: unsupported dtype"),
        return ge::GRAPH_FAILED);
    typeSize = (dataType == ge::DT_FLOAT) ? TYPE_SIZE : HALF_TYPE_SIZE;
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
    // 1、获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2、获取 shape、dtype 信息
    int64_t totalNum;
    ge::DataType dataType;
    int64_t typeSize;
    OP_CHECK_IF(
        GetShapeInfo(context, totalNum, dataType, typeSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeInfo error"),
        return ge::GRAPH_FAILED);

    // 3、获取 WorkspaceSize 信息（即使为 0 也必须声明 workspace slot）
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4、设置 tiling 信息, TilingData 空间由 kernel 侧的 REGISTER_TILING_DEFAULT 决定
    SquareTilingData* tiling = context->GetTilingData<SquareTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 空 Tensor 检查，避免后续除零风险
    if (totalNum == 0) {
        context->SetBlockDim(1);
        if (dataType == ge::DT_FLOAT16) {
            context->SetTilingKey(GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_0));
        } else {
            context->SetTilingKey(GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_1));
        }
        return ge::GRAPH_SUCCESS;
    }

    // 5、多核切分：总元素按核数均分，对齐到 DMA 高效粒度
    //    a) blockFactor 按 512 元素对齐（910B 实测：32B 对齐带宽约为 512B 对齐的70%），
    //       512 元素同时是 32B 的整数倍（FP32: 512×4=2048B），相邻核 CopyOut 的 GM 写越界
    // 风险同样被覆盖；
    //    b) 每核至少 4KB 数据：低于 DMA 效率拐点不开核（样例点 64KB/64核=1KB/核 → 收敛到 16 核×4KB）
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);  // 32B 内的元素数（FP32: 8, FP16: 16）
    int64_t minElemPerCore = MIN_BYTES_PER_CORE / typeSize;   // 4KB 折算的元素数
    int64_t usefulCoreNum = CeilDiv(totalNum, CeilAlign(minElemPerCore, ELEM_ALIGN_FACTOR));
    int64_t coreNumToUse = (coreNum < usefulCoreNum) ? coreNum : usefulCoreNum;
    tiling->totalNum = totalNum;
    tiling->blockFactor = CeilAlign(CeilDiv(totalNum, coreNumToUse), ELEM_ALIGN_FACTOR);
    int64_t usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);

    // 6、UB 切分：按可用 UB 大小和双缓冲 tensor 数量放大 ubFactor
    //    同址连乘 y = x*x：Mul(dst, src, src) 源操作数复用输入 buffer，不申请额外源 buffer，
    //    UB tensor 数量从 AddExample 的 6 份降到 4 份（x x 2 + y x 2），ubFactor 相应放大约 1.5 倍；
    //    ubFactor 按 512 元素（512B 的整数倍）对齐，使每次 MTE2/MTE3 突发都是 512B 整数倍
    uint64_t useDoubleBuffer = (totalNum > MIN_SPLIT_THRESHOLD) ? 1 : 0;
    int64_t bufferNum = useDoubleBuffer ? DOUBLE_BUF_TENSOR_COUNT : SINGLE_BUF_TENSOR_COUNT;
    tiling->ubFactor = FloorAlign(FloorDiv((static_cast<int64_t>(ubSize) / typeSize), bufferNum), ELEM_ALIGN_FACTOR);

    context->SetBlockDim(usedCoreNum);

    // 7、根据输入 dtype 选择 tilingKey（保持原有分派，不改 tilingKey 分派）
    if (dataType == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_0));
    } else {
        context->SetTilingKey(GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_1));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSquare([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SquareCompileInfo {};

IMPL_OP_OPTILING(Square).Tiling(SquareTilingFunc).TilingParse<SquareCompileInfo>(TilingParseForSquare);

} // namespace optiling
