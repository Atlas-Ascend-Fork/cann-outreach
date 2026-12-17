/*!
 * \file gelu_tiling.cpp
 * \brief Gelu 算子 Tiling 实现
 *
 * y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))，单输入单输出、无属性。
 * host 侧按 AIV 核数均分总元素数，并把每个核的数据再按 UB 容量切块；
 * kernel 侧只需按 blockFactor / ubFactor 推进即可。
 *
 * UB 预算必须与 kernel 侧 InitBuffer 一致：
 *   输入队列 + 输出队列（各 BUFFER_NUM 份）
 *   + tmpBufA（1 份多项式中间结果，sizeof(T)）
 *   + tmpBufB（2 份 float，作为常量广播向量与 Tanh 临时空间）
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
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int32_t BUFFER_NUM = 2;                 // kernel 侧每队列 buffer 块数（双缓冲）
constexpr int64_t UB_BLOCK_BYTES = 32;            // UB 数据块大小，与 DataCopy 的 32B 对齐粒度一致
constexpr int64_t UB_RESERVED_BYTES = 32 * 1024;  // 预留 UB，避免队列/事件开销导致越界
constexpr int64_t QUEUE_NUM = 2;                  // 输入队列 + 输出队列
constexpr int64_t TMP_TENSOR_NUM = 1;             // tmpBufA：多项式中间结果
constexpr int64_t FLOAT_BYTES = 4;                // tmpBufB 按 float 申请，兼容 Tanh 内部 float 计算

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
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    auto inputShape = context->GetInputShape(0);
    GeluTilingData* tiling = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 1. dtype 白名单：仅支持 float32 / float16（本题无 bfloat16 规格）
    const ge::DataType dtype = inputDesc->GetDataType();
    OP_CHECK_IF(
        dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "Gelu only supports float32/float16, got %d", static_cast<int32_t>(dtype)),
        return ge::GRAPH_FAILED);
    const bool isFp16 = (dtype == ge::DT_FLOAT16);
    const int64_t typeSize = isFp16 ? 2 : 4;
    // float16 -> MODE_0（half），float -> MODE_1（float）
    const uint32_t schMode = isFp16 ? GELU_TPL_SCH_MODE_0 : GELU_TPL_SCH_MODE_1;

    // 2. shape 各维相乘得到总元素数
    const gert::Shape& shape = EnsureNotScalar(inputShape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "invalid input shape"), return ge::GRAPH_FAILED);
        totalNum *= dim;
    }
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "input tensor is empty"), return ge::GRAPH_FAILED);

    // 3. 多核切分：按 AIV 核数均分，再对齐到 32B，保证每个核的 GM 起始地址对齐
    const int64_t alignElem = UB_BLOCK_BYTES / typeSize;
    int64_t blockFactor = 1;
    int64_t usedCoreNum = 1;
    blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignElem);
    usedCoreNum = CeilDiv(totalNum, blockFactor);
    if (usedCoreNum > coreNum) {
        usedCoreNum = coreNum;
    }

    // 4. UB 切块：2 条队列 × 双缓冲 + tmpBufA(sizeof(T)) + tmpBufB(Tanh 临时空间)
    //    fp32 的 Tanh 内部需要 1 份 float，fp16 需要 2 份 float；
    //    Tanh 临时空间按 32 元素一个 block 取整，小 shape 也至少需要 1 个 block。
    const int64_t tanhTmpBytes = isFp16 ? (2 * FLOAT_BYTES) : FLOAT_BYTES;
    const int64_t tanhMinTmpBytes = 32 * tanhTmpBytes;
    const int64_t bytesPerElem =
        QUEUE_NUM * BUFFER_NUM * typeSize + TMP_TENSOR_NUM * typeSize + tanhTmpBytes;
    const int64_t ubBudget = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES - tanhMinTmpBytes;
    int64_t ubFactor = FloorAlign(ubBudget / bytesPerElem, alignElem);
    OP_CHECK_IF(
        ubFactor < alignElem,
        OP_LOGE(context, "ubSize %lu is too small for Gelu tiling", static_cast<uint64_t>(ubSize)),
        return ge::GRAPH_FAILED);
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->GetRawTilingData()->SetDataSize(sizeof(GeluTilingData));

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    context->SetTilingKey(GET_TPL_TILING_KEY(schMode));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);

} // namespace optiling
