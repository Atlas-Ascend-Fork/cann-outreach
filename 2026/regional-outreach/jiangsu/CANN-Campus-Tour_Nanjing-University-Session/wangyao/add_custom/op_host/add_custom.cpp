/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Host 侧实现：算子原型注册、Shape/DataType 推导、Tiling 计算
 *
 * 算子功能：z = x + y（逐元素加法）
 * 输入 / 输出：x、y、z 均为 2 维张量 [N2, N1]，float16，ND 格式
 */

#include <algorithm>
#include <cstdint>

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

// ---------------------------------------------------------------------------
// 常量定义
// ---------------------------------------------------------------------------
constexpr uint32_t ALIGN_BYTES = 32;                        // AI Core 单次 DMA 的最小对齐粒度
constexpr uint32_t DTYPE_BYTES = 2;                         // float16 单元素字节数
constexpr uint32_t ALIGN_NUM = ALIGN_BYTES / DTYPE_BYTES;   // 32B 对齐 = 16 个 fp16 元素
constexpr uint32_t BUFFER_NUM = 2;                          // 双缓冲（double buffer）
constexpr uint32_t TENSOR_NUM = 3;                          // UB 中需同时容纳 x / y / z 三块数据
constexpr uint64_t UB_RESERVED_BYTES = 8ULL * 1024ULL;      // 预留 UB 给系统与框架
constexpr uint64_t DEFAULT_UB_SIZE = 192ULL * 1024ULL;      // 查询失败时的兜底 UB 容量（910B）
constexpr uint32_t TILING_KEY = 1;                          // 与 kernel 侧 TILING_KEY_IS(1) 对应

static inline uint32_t DivCe(uint64_t a, uint32_t b)
{
    return static_cast<uint32_t>((a + b - 1) / b);
}

static inline uint32_t AlignUp(uint64_t a, uint32_t b)
{
    return DivCe(a, b) * b;
}

static inline uint32_t AlignDown(uint64_t a, uint32_t b)
{
    return static_cast<uint32_t>(a / b) * b;
}

// ---------------------------------------------------------------------------
// Tiling 实现
// ---------------------------------------------------------------------------
static ge::graphStatus AddCustomTilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 1. 校验输入：必须是 2 维、float16，且 x / y 形状一致
    const gert::StorageShape *xShapePtr = context->GetInputShape(0);
    const gert::StorageShape *yShapePtr = context->GetInputShape(1);
    if (xShapePtr == nullptr || yShapePtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "AddCustom: get input shape failed.");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &xShape = xShapePtr->GetStorageShape();
    const gert::Shape &yShape = yShapePtr->GetStorageShape();
    if (xShape.GetDimNum() != 2 || yShape.GetDimNum() != 2) {
        OP_LOGE(context->GetNodeName(), "AddCustom: only 2-D shape [N2, N1] is supported.");
        return ge::GRAPH_FAILED;
    }
    if (xShape.GetShapeSize() != yShape.GetShapeSize()) {
        OP_LOGE(context->GetNodeName(), "AddCustom: shape of x and y must be the same.");
        return ge::GRAPH_FAILED;
    }

    const gert::TensorDesc *xDesc = context->GetInputDesc(0);
    const gert::TensorDesc *yDesc = context->GetInputDesc(1);
    if (xDesc == nullptr || yDesc == nullptr ||
        xDesc->GetDataType() != ge::DT_FLOAT16 || yDesc->GetDataType() != ge::DT_FLOAT16) {
        OP_LOGE(context->GetNodeName(), "AddCustom: only float16 is supported.");
        return ge::GRAPH_FAILED;
    }

    // 本工程按静态 shape 处理；动态 shape（维度为 -1）需要额外的 tiling 策略
    int64_t n2 = xShape.GetDim(0);
    int64_t n1 = xShape.GetDim(1);
    if (n2 < 0 || n1 < 0) {
        OP_LOGE(context->GetNodeName(), "AddCustom: dynamic shape is not supported in this project.");
        return ge::GRAPH_FAILED;
    }
    uint64_t totalLength64 = static_cast<uint64_t>(n2) * static_cast<uint64_t>(n1);
    if (totalLength64 > 0xFFFFFFFFULL) {
        OP_LOGE(context->GetNodeName(), "AddCustom: total length %lu exceeds uint32 range.",
                totalLength64);
        return ge::GRAPH_FAILED;
    }

    // 2. 查询平台信息：AIV 核数、UB 容量
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = ascendcPlatform.GetCoreNum();  // 兼容部分只上报统一核数的平台
    }
    if (coreNum == 0) {
        coreNum = 1;
    }

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0) {
        ubSize = DEFAULT_UB_SIZE;
    }

    // 3. 计算单个 tile 的元素数：UB 需同时容纳 3 块数据 * 双缓冲
    uint64_t ubAvailable = (ubSize > UB_RESERVED_BYTES) ? (ubSize - UB_RESERVED_BYTES) : ubSize;
    uint32_t bytesPerTile = static_cast<uint32_t>(ubAvailable / (TENSOR_NUM * BUFFER_NUM));
    uint32_t maxTileLength = AlignDown(static_cast<uint64_t>(bytesPerTile) / DTYPE_BYTES, ALIGN_NUM);
    if (maxTileLength < ALIGN_NUM) {
        maxTileLength = ALIGN_NUM;
    }

    // 4. 多核切分：每个核负责 perCoreLength 个元素，且起点按 32B 对齐
    uint32_t totalLength = static_cast<uint32_t>(totalLength64);
    uint32_t usedCoreNum = 1;
    uint32_t perCoreLength = 0;
    uint32_t tileLength = ALIGN_NUM;
    uint32_t tileNum = 0;

    if (totalLength > 0) {
        uint32_t coreNeeded = DivCe(totalLength64, maxTileLength);  // 数据量小时不必占满所有核
        usedCoreNum = std::min<uint32_t>(coreNum, std::max<uint32_t>(coreNeeded, 1U));
        perCoreLength = AlignUp(DivCe(totalLength64, usedCoreNum), ALIGN_NUM);
        tileLength = std::min<uint32_t>(maxTileLength, perCoreLength);
        tileLength = AlignDown(tileLength, ALIGN_NUM);
        if (tileLength < ALIGN_NUM) {
            tileLength = ALIGN_NUM;
        }
        tileNum = DivCe(static_cast<uint64_t>(perCoreLength), tileLength);
    }

    // 5. 写入 tiling 数据并设置执行配置
    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_perCoreLength(perCoreLength);
    tiling.set_tileLength(tileLength);
    tiling.set_tileNum(tileNum);
    tiling.set_alignNum(ALIGN_NUM);

    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(TILING_KEY);

    uint8_t *rawTilingData = context->GetRawTilingData()->GetData();
    size_t capacity = context->GetRawTilingData()->GetCapacity();
    if (rawTilingData == nullptr || capacity < tiling.GetDataSize()) {
        OP_LOGE(context->GetNodeName(), "AddCustom: raw tiling buffer is invalid.");
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTilingData, capacity);
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 本算子不需要 workspace
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes != nullptr) {
        workspaceSizes[0] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

// ---------------------------------------------------------------------------
// 算子原型注册 + Shape / DataType 推导
// ---------------------------------------------------------------------------
namespace ops {

static ge::graphStatus InferShape4AddCustom(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;  // 输出与输入同形状
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4AddCustom(gert::InferDataTypeContext *context)
{
    return context->SetOutputDataType(0, context->GetInputDataType(0));
}

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::AddCustomTilingFunc)
            .AddConfig("ascend910b")
            .AddConfig("ascend910_93");
    }
};

OP_ADD(AddCustom);

IMPL_OP_INFERSHAPE(AddCustom)
    .InferShape(InferShape4AddCustom)
    .InferDataType(InferDataType4AddCustom);

}  // namespace ops
