/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual tiling 实现（y = x1 <= x2，bool 输出）
 *
 * 与常规算术算子的差别：输出 dtype 是 bool（1B），UB 预算里输出的双缓冲
 * 不能按输入 dtype 计算，必须单独按 1B/元素记；比较指令还要求 tile 长度
 * 是 256 元素的整数倍，所以所有切分结果统一做 256 元素对齐。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;

constexpr uint64_t WS_BYTES = 0U;
constexpr int64_t ALIGN_ELEMS = 256;
constexpr int64_t OUT_BYTES = 1;          // bool
constexpr int64_t MASK_BYTES = 1;
constexpr int64_t SEL_BYTES = 2;          // zero / one 两个选择值
constexpr int64_t BUFFER_DEPTH = 2;
constexpr int64_t IN_QUEUES = 2;
constexpr int64_t UB_HEADROOM_DIV = 4;    // 只使用 3/4 UB

static ge::graphStatus QueryPlatform(gert::TilingContext* context, uint64_t& ub, int64_t& cores)
{
    fe::PlatFormInfos* info = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, info);
    platform_ascendc::PlatformAscendC platform(info);
    cores = platform.GetCoreNumAiv();
    OP_CHECK_IF(cores <= 0, OP_LOGE(context, "no aiv core"), return ge::GRAPH_FAILED);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    OP_CHECK_IF(ub == 0, OP_LOGE(context, "no ub"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static int64_t NumElements(const gert::Shape& shape)
{
    int64_t n = 1;
    for (size_t d = 0; d < shape.GetDimNum(); ++d) {
        n *= shape.GetDim(d);
    }
    return n;
}

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t aivCores = 0;
    OP_CHECK_IF(QueryPlatform(context, ubSize, aivCores) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "platform query failed"), return ge::GRAPH_FAILED);

    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = WS_BYTES;

    const gert::StorageShape* s1 = context->GetInputShape(0);
    const gert::StorageShape* s2 = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, s1);
    OP_CHECK_NULL_WITH_CONTEXT(context, s2);
    const int64_t n1 = NumElements(s1->GetStorageShape());
    const int64_t n2 = NumElements(s2->GetStorageShape());
    OP_CHECK_IF(n1 <= 0, OP_LOGE(context, "empty input"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(n1 != n2, OP_LOGE(context, "shape mismatch"), return ge::GRAPH_FAILED);

    auto d1 = context->GetInputDesc(0);
    auto d2 = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, d1);
    OP_CHECK_NULL_WITH_CONTEXT(context, d2);
    const ge::DataType dtype = d1->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
                OP_LOGE(context, "unsupported dtype"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(d2->GetDataType() != dtype,
                OP_LOGE(context, "dtype mismatch"), return ge::GRAPH_FAILED);

    const int64_t inBytes = (dtype == ge::DT_FLOAT16) ? 2 : 4;
    const int64_t bytesPerElem =
        IN_QUEUES * BUFFER_DEPTH * inBytes + BUFFER_DEPTH * OUT_BYTES + MASK_BYTES + SEL_BYTES;

    const int64_t usableUb = static_cast<int64_t>(ubSize) / UB_HEADROOM_DIV * (UB_HEADROOM_DIV - 1);
    int64_t ubLimit = (usableUb / bytesPerElem / ALIGN_ELEMS) * ALIGN_ELEMS;
    OP_CHECK_IF(ubLimit < ALIGN_ELEMS, OP_LOGE(context, "ub too small"), return ge::GRAPH_FAILED);

    const int64_t blockFactor = CeilAlign(CeilDiv(n1, aivCores), ALIGN_ELEMS);
    const int64_t ubFactor = (blockFactor < ubLimit) ? blockFactor : ubLimit;
    const int64_t blockDim = CeilDiv(n1, blockFactor);

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = n1;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->GetRawTilingData()->SetDataSize(sizeof(LessEqualTilingData));
    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    if (dtype == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0));
    } else {
        context->SetTilingKey(GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseLessEqualTiling([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual)
    .Tiling(LessEqualTilingFunc)
    .TilingParse<LessEqualCompileInfo>(ParseLessEqualTiling);

} // namespace optiling
