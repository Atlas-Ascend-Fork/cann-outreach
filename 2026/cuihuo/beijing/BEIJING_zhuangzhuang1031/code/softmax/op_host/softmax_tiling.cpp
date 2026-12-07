/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;

constexpr uint32_t WS_SYS_SIZE = 0U;
// 打包通道上限（两个 32 位量塞进一个 int64 字段，见 PackU32）
constexpr int64_t PACK_U32_LIMIT = 0xFFFFFFFFLL;
// totalNum 字段：bit62 存 bf16 标志（bf16 与 half 共用 MODE_0），低 62 位存真实元素数
constexpr int64_t TOTAL_NUM_LIMIT = 0x3FFFFFFFFFFFFFFFLL;
constexpr int64_t BF16_FLAG = 0x4000000000000000LL;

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

// 模板 TilingData 只有 totalNum / blockFactor / ubFactor 三个 int64 字段，
// 这里与 kernel 约定把两个 32 位量打包进一个字段（kernel 侧 softmax.h 同步解包）：
//   blockFactor 字段：低 32 位 = blockFactor，高 32 位 = axisSize
//   ubFactor    字段：低 32 位 = ubFactor，   高 32 位 = innerSize
//   totalNum    字段保持真实总元素数，outerSize 在 kernel 侧由除法还原
static inline int64_t PackU32(int64_t low, int64_t high)
{
    return static_cast<int64_t>((static_cast<uint64_t>(high) << 32) | static_cast<uint64_t>(low));
}

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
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

    // 根据输入 dtype 选择 tilingKey 和元素大小（模板仅定义 MODE_0 / MODE_1）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    const bool isBf16 = (dtype == ge::DT_BF16);

    int64_t elemSize = 4;
    uint64_t tilingKey = 0;
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        elemSize = 2;
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_FLOAT) {
        elemSize = 4;
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    } else {
        OP_LOGE(context, "unsupported input dtype for Softmax");
        return ge::GRAPH_FAILED;
    }

    // 解析输入形状和 softmax 轴，拆分为 outer x axis x inner
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape& shape = inputShapePtr->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());

    int64_t outer = 1;
    int64_t axis = 1;
    int64_t inner = 1;
    if (rank > 0) {
        auto attrs = context->GetAttrs();
        OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        OP_CHECK_NULL_WITH_CONTEXT(context, dimPtr);

        int64_t dim = *dimPtr;
        if (dim < 0) {
            dim += rank;
        }
        OP_CHECK_IF(
            dim < 0 || dim >= rank,
            OP_LOGE(context, "invalid dim for Softmax"),
            return ge::GRAPH_FAILED);

        for (int64_t i = 0; i < dim; ++i) {
            outer *= shape.GetDim(i);
        }
        axis = shape.GetDim(dim);
        for (int64_t i = dim + 1; i < rank; ++i) {
            inner *= shape.GetDim(i);
        }
    }
    const int64_t totalNum = outer * axis * inner;
    const int64_t rows = outer * inner;

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // UB 预算：输入/输出队列(各 BUFFER_NUM 份) + 2 份 float 计算缓存
    // 非尾轴场景额外需要 accMax / accSum 两份 float 缓存（16 字节/元素）
    constexpr int64_t QUEUE_BUFFER_NUM = 2;
    constexpr int64_t UB_RESERVE = 32 * 1024;
    const int64_t extraBytes = (inner > 1) ? 16 : 0;
    const int64_t bytesPerElem = elemSize * QUEUE_BUFFER_NUM * 2 + 8 + extraBytes;
    const uint64_t ubAvail = (ubSize > static_cast<uint64_t>(UB_RESERVE)) ?
                                 (ubSize - static_cast<uint64_t>(UB_RESERVE)) :
                                 (ubSize / 2);
    int64_t ubFactor = static_cast<int64_t>(ubAvail / static_cast<uint64_t>(bytesPerElem));
    // 尾轴按 softmax 轴长度切块，非尾轴按 inner（一次处理的列数）切块
    const int64_t ubLimit = (inner > 1) ? inner : axis;
    if (ubLimit <= 0) {
        ubFactor = 1;
    } else if (ubFactor > ubLimit) {
        ubFactor = ubLimit;
    }
    if (ubFactor < 1) {
        ubFactor = 1;
    }

    // 尾轴按行（outer * inner）切分，非尾轴按 outer 切分
    int64_t blockDim = 1;
    int64_t blockFactor = 0;
    const int64_t workNum = (inner > 1) ? outer : rows;
    if (workNum > 0) {
        blockDim = (coreNum < workNum) ? coreNum : workNum;
        if (blockDim < 1) {
            blockDim = 1;
        }
        blockFactor = CeilDiv(workNum, blockDim);
    }

    OP_CHECK_IF(
        axis > PACK_U32_LIMIT || inner > PACK_U32_LIMIT || ubFactor > PACK_U32_LIMIT ||
            blockFactor > PACK_U32_LIMIT || totalNum > TOTAL_NUM_LIMIT,
        OP_LOGE(context, "shape is too large for packed tiling data"),
        return ge::GRAPH_FAILED);

    // 按约定打包（kernel 侧 softmax.h 解包），见 PackU32 注释；bf16 标志放进 totalNum 的 bit62
    tiling->totalNum = isBf16 ? (totalNum | BF16_FLAG) : totalNum;
    tiling->blockFactor = PackU32(blockFactor, axis);
    tiling->ubFactor = PackU32(ubFactor, inner);

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling
