/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现（op_host 侧）
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;           // 纯 Vector 计算，无额外 workspace
constexpr int64_t TYPE_SIZE = 4;               // 按最大 dtype（float32）估算 UB 占用
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;  // 每核至少处理的元素数，小 shape 时少启核
constexpr int64_t UB_QUEUE_NUM = 4;            // input/x1/x2 三条 VECIN + y 一条 VECOUT
constexpr int64_t UB_BUFFER_NUM = 2;           // 队列双缓冲，与 kernel 侧 BUFFER_NUM 一致
constexpr int64_t UB_TMP_NUM = 2;              // prodBuf/valueBuf 两块临时 Tensor
constexpr int64_t UB_RESERVE = 2;              // 预留一半 UB 给框架临时空间
constexpr int64_t MAX_TILE = 4096;             // 单次 UB 分块上限，与 kernel 侧一致

static const gert::Shape g_vec_1_shape = {1};

static void EnsureNotScalar(const gert::StorageShape* storageShape, const gert::Shape& vec1Shape,
                            const char* inputName, const char* opName)
{
    if (storageShape == nullptr) {
        return;
    }
    auto& shape = storageShape->GetOriginShape();
    if (shape.GetDimNum() == 0) {
        shape = vec1Shape;
    }
}

static ge::graphStatus GetPlatformInfo(const gert::TilingContext* context, fe::PlatFormInfos& platFormInfos)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    platFormInfos = *platformInfo;
    return ge::GRAPH_SUCCESS;
}

static void GetWorkspaceSize(const uint64_t ubSize, const uint32_t sysWorkSpaceSize, const uint32_t userTileBufferSize,
                             size_t* workspaces)
{
    if (userTileBufferSize == 0) {
        workspaces[0] = sysWorkSpaceSize;
        return;
    }
    workspaces[0] = userTileBufferSize + sysWorkSpaceSize + ubSize;
}

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    // 1. 平台信息：AIV 核数、UB 大小
    fe::PlatFormInfos platformInfo;
    OP_CHECK_IF(GetPlatformInfo(context, platformInfo) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "get platform info failed."), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(&platformInfo);
    const int64_t maxAIVNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(maxAIVNum <= 0, OP_LOGE(context, "maxAIVNum is 0."), return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0."), return ge::GRAPH_FAILED);

    // 2. workspace：纯 Vector 计算无额外 workspace
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    GetWorkspaceSize(ubSize, WS_SYS_SIZE, 0, workspace[0]);

    // 3. 取出 TilingData
    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 4. 属性下发：value（float，缺省按 1.0 处理）；reserved 显式清零保证序列化确定
    const float* valuePtr = context->GetAttrs()->GetAttrPointer<float>(0);
    tiling->value = (valuePtr != nullptr) ? *valuePtr : 1.0f;
    tiling->reserved = 0;

    // 5. 标量形状保护；按输入 dtype 选择模板实例：float16 -> MODE_0（half），float32 -> MODE_1（float）
    EnsureNotScalar(context->GetInputShape(0), g_vec_1_shape, "input", "Addcmul");
    EnsureNotScalar(context->GetInputShape(1), g_vec_1_shape, "x1", "Addcmul");
    EnsureNotScalar(context->GetInputShape(2), g_vec_1_shape, "x2", "Addcmul");
    const auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    if (dtype == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0));
    } else {
        context->SetTilingKey(GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1));
    }

    // 6. 三输入同形状，以第 0 个输入为准，shape 逐维相乘得到总元素数
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& shape = inputShape->GetStorageShape();
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        totalNum *= shape.GetDim(i);
    }
    tiling->totalNum = totalNum;

    if (totalNum <= 0) {
        // 空张量：kernel 侧直接返回
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    // 7. 多核切分：每核至少 MIN_SPLIT_THRESHOLD 个元素，再均分
    int64_t usedCoreNum = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
    usedCoreNum = usedCoreNum < 1 ? 1 : usedCoreNum;
    usedCoreNum = usedCoreNum > maxAIVNum ? maxAIVNum : usedCoreNum;
    const int64_t blockFactor = CeilDiv(totalNum, usedCoreNum);
    tiling->blockFactor = blockFactor;

    // 8. UB 分块：按 UB 预算（4 条双缓冲队列 + 2 块临时 Tensor，预留一半 UB）估算，上限 MAX_TILE
    int64_t maxTile = static_cast<int64_t>(ubSize) /
                      (UB_RESERVE * (UB_QUEUE_NUM * UB_BUFFER_NUM + UB_TMP_NUM) * TYPE_SIZE);
    maxTile = maxTile > MAX_TILE ? MAX_TILE : maxTile;
    maxTile = maxTile < 1 ? 1 : maxTile;
    tiling->ubFactor = blockFactor < maxTile ? blockFactor : maxTile;

    // 9. 启动核数
    context->SetBlockDim(static_cast<uint32_t>(CeilDiv(totalNum, blockFactor)));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
