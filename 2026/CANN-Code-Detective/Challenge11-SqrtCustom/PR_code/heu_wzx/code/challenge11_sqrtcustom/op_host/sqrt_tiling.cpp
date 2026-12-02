/*!
 * \file sqrt_tiling.cpp
 * \brief Sqrt 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/sqrt_tiling_data.h"
#include "../op_kernel/sqrt_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t BUFFER_NUM = 2;  // x、y 队列 buffer 双缓冲流水
constexpr int64_t ALIGN_BYTES = 32;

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

int operator ""_B(unsigned long long int num) {
    return num;
}

static ge::graphStatus SqrtTilingFunc(gert::TilingContext* context)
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

    SqrtTilingData* tiling = context->GetTilingData<SqrtTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 1. 从输入 shape 获取总元素数
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(0));
    const gert::Shape xShape = EnsureNotScalar(context->GetInputShape(0)->GetStorageShape());
    int64_t totalNum = xShape.GetShapeSize();
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "totalNum is %ld, invalid", totalNum), return ge::GRAPH_FAILED);

    // 2. 根据 dtype 确定元素大小
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    int64_t typeSize = (inputDesc->GetDataType() == ge::DT_FLOAT16) ? 2 : 4;

    // 3. 根据 UB 容量计算每次迭代处理的元素数 ubFactor
    //    开销 = 队列 buffer（x、y 各 BUFFER_NUM 份）+ 非队列中间量（half 需要两个 float tmp）
    //      float: 2 * 4B * BUFFER_NUM = 16B
    //      half : 2 * 2B * BUFFER_NUM + 2 * 4B = 16B
    //    ubFactor 向下对齐到 32B 对应的元素数（float 8 个、half 16 个）
    int64_t bytesPerElem = 2 * typeSize * BUFFER_NUM + ((typeSize == 2) ? 2 * sizeof(float) : 0);
    int64_t alignNum = ALIGN_BYTES / typeSize;
    int64_t ubFactor = ubSize / bytesPerElem / alignNum * alignNum;
    OP_CHECK_IF(ubFactor <= 0, OP_LOGE(context, "ubSize %lu is too small", ubSize), return ge::GRAPH_FAILED);

    // 4. 计算核数：单核至少能吃满一轮 ubFactor 才值得多开核
    int64_t blockDim = CeilDiv(totalNum, ubFactor);
    blockDim = (blockDim > coreNum) ? coreNum : blockDim;
    if (blockDim < 1) {
        blockDim = 1;
    }

    // 5. 大小核切分：前 formerNum 个核满载 formerLength，剩余元素交给尾核处理
    int64_t formerLength = CeilDiv(totalNum, blockDim);
    int64_t formerNum = totalNum / formerLength;
    int64_t tailLength = totalNum - formerNum * formerLength;

    tiling->totalNum = totalNum;
    tiling->formerNum = formerNum;
    tiling->formerLength = formerLength;
    tiling->tailLength = tailLength;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(blockDim);

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey = 0;
    switch (inputDesc->GetDataType()) {
        case ge::DT_FLOAT:
            tilingKey = GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_0);
            break;
        case ge::DT_FLOAT16:
            tilingKey = GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_1);
            break;
        default:
            OP_LOGE(context, "unsupported dtype %d", static_cast<int32_t>(inputDesc->GetDataType()));
            return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSqrt([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SqrtCompileInfo {};

IMPL_OP_OPTILING(Sqrt).Tiling(SqrtTilingFunc).TilingParse<SqrtCompileInfo>(TilingParseForSqrt);

} // namespace optiling
