/*!
 * \file abs_tiling.cpp
 * \brief Abs 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/abs_tiling_data.h"
#include "../op_kernel/abs_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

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

static ge::graphStatus AbsTilingFunc(gert::TilingContext* context)
{
    // 读取硬件平台信息，包括 UB 大小和 AI Core 数量。
    uint64_t ubSize = 0;
    int64_t coreNum = 0;

    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // Abs 不需要额外 workspace，这里会把 workspace 大小设置为 0。
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 获取输入张量的存储形状。
    const gert::StorageShape* inputStorageShape =
        context->GetInputShape(0);

    if (inputStorageShape == nullptr) {
        OP_LOGE(context, "Abs input shape is null");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& inputShape =
        inputStorageShape->GetStorageShape();

    // 计算输入张量的总元素数量。
    // 题目输入为 (8, 2048)，因此 totalNum = 16384。
    int64_t totalNum = 1;

    for (size_t i = 0; i < inputShape.GetDimNum(); ++i) {
        const int64_t dim = inputShape.GetDim(i);

        if (dim <= 0) {
            OP_LOGE(context, "Abs input dimension must be positive");
            return ge::GRAPH_FAILED;
        }

        totalNum *= dim;
    }

    if (totalNum <= 0) {
        OP_LOGE(context, "Abs input element count is invalid");
        return ge::GRAPH_FAILED;
    }

    // 当前先使用单核处理，和模板中的 Kernel 单元测试保持一致。
    const uint32_t blockDim = 1;

    // 单核负责处理全部输入元素。
    const int64_t blockFactor = totalNum;

    // 读取输入数据类型。
    const auto* inputDesc = context->GetInputDesc(0);

    if (inputDesc == nullptr) {
        OP_LOGE(context, "Abs input descriptor is null");
        return ge::GRAPH_FAILED;
    }

    const ge::DataType inputType = inputDesc->GetDataType();

    // 当前 Kernel 只实现 float16 和 float32。
    int64_t elementBytes = 0;
    uint64_t tilingKey = 0;

    if (inputType == ge::DT_FLOAT16) {
        // abs.cpp 中的 TILING_KEY_ABS_MODE_0 使用 half。
        elementBytes = 2;
        tilingKey =
            GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_0);
    } else if (inputType == ge::DT_FLOAT) {
        // abs.cpp 中的 TILING_KEY_ABS_MODE_1 使用 float。
        elementBytes = 4;
        tilingKey =
            GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_1);
    } else {
        OP_LOGE(
            context,
            "Abs only supports float16 and float32");
        return ge::GRAPH_FAILED;
    }

    // 输入队列和输出队列各使用双缓冲。
    // 总共需要 4 个 UB 缓冲区。
    constexpr int64_t QUEUE_COUNT = 4;

    // 根据 UB 大小计算理论上能够处理的元素数量。
    int64_t ubFactor =
        static_cast<int64_t>(
            ubSize / (QUEUE_COUNT * elementBytes));

    // 为了和当前测试以及固定题目规模保持一致，
    // 每次最多处理 4096 个元素。
    constexpr int64_t MAX_UB_FACTOR = 4096;

    if (ubFactor > MAX_UB_FACTOR) {
        ubFactor = MAX_UB_FACTOR;
    }

    // 最后一批不能超过总元素数。
    if (ubFactor > totalNum) {
        ubFactor = totalNum;
    }

    // DataCopy 通常要求数据满足一定对齐。
    // float32 每 8 个元素是 32 字节；
    // float16 每 16 个元素是 32 字节。
    const int64_t alignElements = 32 / elementBytes;

    ubFactor =
        (ubFactor / alignElements) * alignElements;

    if (ubFactor <= 0) {
        OP_LOGE(context, "Calculated ubFactor is invalid");
        return ge::GRAPH_FAILED;
    }

    // 获取 TilingData，并写入 Kernel 需要的参数。
    AbsTilingData* tiling =
        context->GetTilingData<AbsTilingData>();

    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    // 设置 Kernel 启动核数和模板选择键。
    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAbs([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AbsCompileInfo {};

IMPL_OP_OPTILING(Abs).Tiling(AbsTilingFunc).TilingParse<AbsCompileInfo>(TilingParseForAbs);

} // namespace optiling
