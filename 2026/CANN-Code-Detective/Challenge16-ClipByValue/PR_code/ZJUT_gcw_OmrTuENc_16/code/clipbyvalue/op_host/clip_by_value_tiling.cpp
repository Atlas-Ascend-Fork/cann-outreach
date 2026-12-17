/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 *
 * tilingData 只有两个 uint32 字段：totalLength / tileNum。
 * 字段名与顺序被 tests/ut 写死（kernel UT 直接赋值，host UT 按 int64 逐字比对
 * "34359754752" = 16384 | (8 << 32)），因此不能改名、不能加字段。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

constexpr uint32_t TILE_NUM = 8;                                        // 单核内分块数，与 UT 期望值一致
constexpr uint32_t BLOCK_DIM = 8;                                       // 期望启动核数
constexpr int64_t MAX_TOTAL_LENGTH = static_cast<int64_t>(0xFFFFFFFF);  // totalLength 为 uint32

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    // 1. 获取输入 dtype，按模板参数选择 tilingKey（float -> float 实例，float16 -> float16 实例）
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        OP_LOGE(context, "GetInputDesc(0) is nullptr");
        return ge::GRAPH_FAILED;
    }
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    // 2. 输入 shape 逐维相乘得到总元素数（三个输入同形状，取第 0 个即可）
    //    全程 int64 累加，逐维校验动态维与上界，避免 int32 溢出
    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        OP_LOGE(context, "GetInputShape(0) is nullptr");
        return ge::GRAPH_FAILED;
    }
    int64_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        int64_t dim = xShape->GetStorageShape().GetDim(i);
        if (dim < 0) {
            OP_LOGE(context, "dynamic dim is not supported, dim[%zu] = %ld", i, dim);
            return ge::GRAPH_FAILED;
        }
        totalLength *= dim;
        if (totalLength < 0 || totalLength > MAX_TOTAL_LENGTH) {
            OP_LOGE(context, "totalLength overflow: %ld", totalLength);
            return ge::GRAPH_FAILED;
        }
    }
    if (totalLength <= 0) {
        OP_LOGE(context, "totalLength is 0");
        return ge::GRAPH_FAILED;
    }

    // 3. 写入 tilingData：字段顺序与结构体严格一致，totalLength 在前、tileNum 在后
    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    if (tiling == nullptr) {
        OP_LOGE(context, "GetTilingData is nullptr");
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = static_cast<uint32_t>(totalLength);
    tiling->tileNum = TILE_NUM;
    context->GetRawTilingData()->SetDataSize(sizeof(ClipByValueTilingData));

    // 4. 配置启动核数（不超过总元素数，避免空核）与 workspace 大小
    uint32_t blockDim = BLOCK_DIM;
    if (static_cast<int64_t>(blockDim) > totalLength) {
        blockDim = static_cast<uint32_t>(totalLength);
    }
    context->SetBlockDim(blockDim);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        OP_LOGE(context, "GetWorkspaceSizes(1) is nullptr");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
