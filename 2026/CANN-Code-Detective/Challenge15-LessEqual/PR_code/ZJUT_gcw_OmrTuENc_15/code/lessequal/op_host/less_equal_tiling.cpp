/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 *
 * y = (x1 <= x2)，输出 bool（1 字节/元素）
 * 两个输入同 shape，按第 0 个输入计算总元素数；8 核切分，单核内按 TILE_NUM 分块。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

const uint32_t TILE_NUM = 8;   // 单核内分块数
const uint32_t BLOCK_DIM = 8;  // 期望启动核数
const int64_t MAX_TOTAL_LENGTH = static_cast<int64_t>(0xFFFFFFFF);  // totalLength 为 uint32

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    // 1. 获取输入 dtype，按模板参数选择 tilingKey
    //    线上 tiling_key.h 为 ASCENDC_TPL_UINT_DECL(schMode, 1, ...)，模板参数是 uint32_t 非类型参数，
    //    tilingKey 即 schMode 的取值：0 -> float16 实例，1 -> float32 实例（与 less_equal.cpp 一致）
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        OP_LOGE(context, "GetInputDesc(0) is nullptr");
        return ge::GRAPH_FAILED;
    }
    bool isHalf = (inputDesc->GetDataType() == ge::DT_FLOAT16);

    // 2. 输入 shape 逐维相乘得到总元素数（两个输入同 shape，取一个即可）
    //    全程 int64 累加，并做范围 / 动态维校验，避免 int32 溢出
    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    if (tiling == nullptr || x1Shape == nullptr) {
        OP_LOGE(context, "tiling or input shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    int64_t totalLength = 1;
    for (size_t i = 0; i < x1Shape->GetStorageShape().GetDimNum(); i++) {
        int64_t dim = x1Shape->GetStorageShape().GetDim(i);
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

    // 3. 写入 tiling 数据
    tiling->totalLength = static_cast<uint32_t>(totalLength);
    tiling->tileNum = TILE_NUM;
    context->GetRawTilingData()->SetDataSize(sizeof(LessEqualTilingData));

    // 4. 配置启动核数与 workspace 大小
    uint32_t blockDim = BLOCK_DIM;
    if (static_cast<int64_t>(blockDim) > totalLength) {
        blockDim = static_cast<uint32_t>(totalLength);
    }
    if (blockDim < 1) {
        blockDim = 1;
    }
    context->SetBlockDim(blockDim);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        OP_LOGE(context, "GetWorkspaceSizes(1) is nullptr");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;

    // 5. tilingKey 与 schMode 的取值一一对应：0 -> float16，1 -> float32
    context->SetTilingKey(isHalf ? 0UL : 1UL);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
