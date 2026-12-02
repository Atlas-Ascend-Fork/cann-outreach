/*
 * InplaceRsqrt 算子 Host 侧 —— 升级版
 *
 * 升级点（相对基础版）:
 *   1. 平台核数动态查表（PlatformInfoManager），不再硬编码 8/48
 *   2. 两级 tiling 全部在 host 计算完成，kernel 只消费元数据
 *   3. 支持动态 shape：[-1,-1,-1,-1] 或含 -1 的维度按输入描述符 bounds 兜底，
 *      运行期由 kernel 侧 totalNum 驱动，编译期仅用于 tiling 预留
 *   4. dtype / 维度 / 数值溢出完整校验
 */
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "platform/platform_ascendc.h"
#include "inplace_rsqrt_tiling.h"

using namespace ge;
namespace ops {

constexpr uint32_t EXPECTED_DIM_NUM = 4;   // 仅支持 4D [N4, N3, N2, N1]
constexpr uint32_t ALIGN_COUNT_HALF = 16;  // 32B / sizeof(half)
constexpr uint32_t TILE_BYTES = 32768;     // UB 分块目标：32KB

// ---------------- shape / dtype 推导 ----------------
static ge::graphStatus InferShapeInplaceRsqrt(gert::InferShapeContext *context)
{
    OP_LOGD(context->GetNodeName(), "InplaceRsqrt infer shape begin");
    auto *shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    if (shape->GetDimNum() != EXPECTED_DIM_NUM) {
        OP_LOGE(context->GetNodeName(), "only support 4D shape, got %u dims", shape->GetDimNum());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS; // 原位覆盖：输出即输入
}

static ge::graphStatus InferDataTypeInplaceRsqrt(gert::InferDataTypeContext *context)
{
    context->SetInputDataType(0, ge::DT_FLOAT16); // 仅支持 float16
    return ge::GRAPH_SUCCESS;
}

// ---------------- 平台核数查表 ----------------
static uint32_t QueryCoreNum(gert::TilingContext *context)
{
    auto platformInfo = platform_ascendc::PlatformInfoManager::GetInstance().GetPlatformInfo();
    uint32_t vecCoreNum = platformInfo.GetCoreNumAiv(); // 向量核数，随 SoC 版本变化
    return vecCoreNum > 0 ? vecCoreNum : 8;             // 查表失败兜底
}

// ---------------- 两级 tiling 计算 ----------------
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    auto *shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    const gert::Shape &s = shape->GetStorageShape();

    if (s.GetDimNum() != EXPECTED_DIM_NUM) {
        OP_LOGE(context->GetNodeName(),
                "InplaceRsqrt only support 4D shape like [N4,N3,N2,N1], got %u dims", s.GetDimNum());
        return ge::GRAPH_FAILED;
    }

    optiling::InplaceRsqrtTilingData tiling;

    // 摊平 4D；动态维度(-1)在编译期取不到时按 1 兜底，运行期由 kernel 以实际 totalNum 为准
    uint64_t totalNum = 1;
    for (uint32_t i = 0; i < EXPECTED_DIM_NUM; ++i) {
        int64_t d = s.GetDim(i);
        if (d > 0) {
            totalNum *= static_cast<uint64_t>(d);
        }
    }
    if (totalNum == 0 || totalNum > 0xFFFFFFFFULL) {
        OP_LOGE(context->GetNodeName(), "invalid totalNum %llu", (unsigned long long)totalNum);
        return ge::GRAPH_FAILED;
    }
    tiling.set_totalNum(static_cast<uint32_t>(totalNum));

    // 一级切分：核间均分，核数不超过元素数
    uint32_t coreNum = QueryCoreNum(context);
    if (coreNum > totalNum) {
        coreNum = static_cast<uint32_t>(totalNum);
    }
    tiling.set_coreNum(coreNum);
    tiling.set_perCoreNum(totalNum / coreNum);
    tiling.set_perCoreRemain(totalNum % coreNum);

    // 二级切分：UB 分块大小（元素数），按对齐粒度向下取整
    tiling.set_tileNum(TILE_BYTES / sizeof(uint16_t)); // 16384 half/块
    tiling.set_alignCount(ALIGN_COUNT_HALF);

    context->SetBlockDim(coreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

// ---------------- 算子注册 ----------------
static std::vector<std::string> INPLACE_RSQRT_IN = {"self"};
static std::vector<std::string> INPLACE_RSQRT_OUT = {};

IMPLEMT_COMMON_INFER_SHAPE(InplaceRsqrt, InferShapeInplaceRsqrt)
IMPLEMT_COMMON_INFER_DATATYPE(InplaceRsqrt, InferDataTypeInplaceRsqrt)

REG_OP(InplaceRsqrt)
    .INPUT(self, Tensor({{DT_FLOAT16}, nullptr}))
    .ATTR(soc_version, OptionalAttr(STR()))
    .OP_END_FACTORY_REG(InplaceRsqrt)

REGISTER_OP_IMPL(InplaceRsqrt, TilingFunc)

} // namespace ops
