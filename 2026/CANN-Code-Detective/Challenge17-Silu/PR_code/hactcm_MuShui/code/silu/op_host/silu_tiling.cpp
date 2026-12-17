/*!
 * \file silu_tiling.cpp
 * \brief Silu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

namespace ops {
// InferShapeSilu 实现与 IMPL_OP_INFERSHAPE 注册统一在本翻译单元：
// silu_infershape.cpp 保留为空占位（CANN 9.0.0 链接阶段 IMPL_OP_INFERSHAPE 与
// IMPL_OP_OPTILING 会生成同名符号，分文件注册会 multiple definition）
static ge::graphStatus InferShapeSilu(gert::InferShapeContext* context)
{
    const gert::Shape* input_shape = context->GetInputShape(0);
    for (size_t i = 0; i < 1; i++) {
        gert::Shape* output_shape = context->GetOutputShape(i);
        if (output_shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        if (input_shape != nullptr) {
            *output_shape = *input_shape;
        }
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Silu).InferShape(InferShapeSilu);
} // namespace ops

namespace optiling {

using Ops::Base::CeilDiv;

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
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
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

    SiluTilingData* tiling = context->GetTilingData<SiluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 获取输入 dtype，按模板参数选择 tilingKey（float -> float 实例，float16 -> float16 实例）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    // 输入 shape 逐维相乘得到总元素数
    const gert::StorageShape* x_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    int64_t totalLength = 1;
    for (size_t i = 0; i < x_shape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= x_shape->GetStorageShape().GetDim(i);
    }
    // tilingData->totalLength 为 uint32（与初始模板布局一致，UT 按此布局逐字比对），
    // 元素数超过 uint32 上限（4294967295 = 2^32-1）时 static_cast 会静默回绕成小值，
    // kernel 只处理截断后的一段、剩余输出未写（无报错的静默错误）。
    // 此处显式校验上限，超限直接失败。平台编译器为 -std=c++11，
    // 不提供 cstdint 头（无 UINT32_MAX 宏），故直接用字面量，不引入额外头文件依赖。
    OP_CHECK_IF(
        totalLength > 4294967295LL,
        OP_LOGE(context, "totalLength %ld exceeds uint32 range", totalLength),
        return ge::GRAPH_FAILED);
    tiling->totalLength = static_cast<uint32_t>(totalLength);

    // tileNum：单核内分块数（固定 8，与 kernel 侧 TILE_NUM 常量一致）
    constexpr uint32_t TILE_NUM = 8;
    tiling->tileNum = TILE_NUM;

    // 多核切分：启动全部 AIV 核（coreNum）。每核处理上限 blockFactor =
    // ceil(totalLength / coreNum) 由 kernel 侧自行重算（原生算术），尾核只处理
    // 剩余部分（remainder 边界），核间不重叠、全覆盖、不越界。
    context->SetBlockDim(coreNum);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling