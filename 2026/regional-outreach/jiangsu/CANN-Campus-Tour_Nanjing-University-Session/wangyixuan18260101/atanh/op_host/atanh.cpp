/**
 * @file    atanh.cpp
 * @brief   Atanh 算子 Host 侧实现（Tiling / Shape 推导 / 数据类型推导 / 算子原型注册）
 *
 * 数学表达式： y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
 *   - x、y 均为 4 维张量，shape 形如 [N4, N3, N2, N1]
 *   - 输入、输出 dtype 均为 float16，数据格式均为 ND
 *   - 逐元素映射，输入输出 shape / dtype 完全一致，不支持广播与多输入
 *
 * 本文件包含四部分：
 *   1. TilingFunc      —— 计算 tiling 参数（每核数据量、分块长度）并序列化写入上下文
 *   2. InferShape      —— 输出 shape 推导（校验 4 维，输出与输入一致）
 *   3. InferDataType   —— 输出 dtype 推导（校验 float16，输出与输入一致）
 *   4. Atanh           —— 算子原型注册（输入输出、格式、tiling 函数、SoC 配置）
 */
#include <cstdint>

#include "atanh_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr uint32_t DEFAULT_CORE_NUM = 8;                // 取不到平台信息时的兜底核数
constexpr uint32_t ELEM_BYTES = 2;                      // float16 单元素字节数
constexpr uint32_t ALIGN_NUM = 32 / ELEM_BYTES;         // 32B 对齐对应的元素个数（16）
// UB 中每个元素占用的字节数：
//   float16 输入队列 2 buffer + float16 输出队列 2 buffer = 2 * 2 + 2 * 2 = 8 B
//   float32 中间量 4 个 buffer（x 副本 / 1+x / 1-x / 比值） = 4 * 4 = 16 B
constexpr uint32_t UB_BYTES_PER_ELEM = 24;
constexpr uint32_t MAX_TILE_LENGTH = 4096;              // 单次处理元素上限，控制 UB 占用
constexpr uint32_t MIN_TILE_LENGTH = 512;               // 单次处理元素下限，避免切分过碎
constexpr uint64_t DEFAULT_UB_SIZE = 192ULL * 1024ULL;  // 兜底 UB 大小（192KB）

inline uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }
inline uint32_t AlignUp(uint32_t value, uint32_t align) { return CeilDiv(value, align) * align; }
inline uint32_t AlignDown(uint32_t value, uint32_t align) { return (value / align) * align; }
}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AtanhTilingData tiling;

    // ---- 1. 取输入 shape，计算元素总个数 -----------------------------------
    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "get input x shape failed");
        return ge::GRAPH_FAILED;
    }
    const int64_t totalLength64 = xShape->GetOriginShape().GetShapeSize();
    if (totalLength64 <= 0) {
        OP_LOGE(context->GetNodeName(), "input shape size must be positive, but got %ld",
                static_cast<long>(totalLength64));
        return ge::GRAPH_FAILED;
    }
    if (totalLength64 > static_cast<int64_t>(UINT32_MAX)) {
        OP_LOGE(context->GetNodeName(), "input shape size %ld is out of uint32 range",
                static_cast<long>(totalLength64));
        return ge::GRAPH_FAILED;
    }
    const uint32_t totalLength = static_cast<uint32_t>(totalLength64);

    // ---- 2. 校验输入 dtype（本算子仅支持 float16） --------------------------
    const gert::CompileTimeTensorDesc *xDesc = context->GetInputDesc(0);
    if (xDesc != nullptr && xDesc->GetDataType() != ge::DT_FLOAT16) {
        OP_LOGE(context->GetNodeName(), "only float16 is supported, but got dtype %d",
                static_cast<int32_t>(xDesc->GetDataType()));
        return ge::GRAPH_FAILED;
    }

    // ---- 3. 取平台信息（AI Core 核数、UB 大小），取不到时使用兜底值 ----------
    uint32_t coreNum = DEFAULT_CORE_NUM;
    uint64_t ubSize = DEFAULT_UB_SIZE;
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        platform_ascendc::PlatformAscendC platform(platformInfo);
        const uint32_t aivNum = platform.GetCoreNumAiv();
        if (aivNum > 0) {
            coreNum = aivNum;
        }
        uint64_t platformUbSize = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, platformUbSize);
        if (platformUbSize > 0) {
            ubSize = platformUbSize;
        }
    }

    // ---- 4. 核间切分：每核负责的元素个数按 32B 对齐 -------------------------
    // 对齐后仍保证 coreNum * blockLength >= totalLength，因此所有数据都被覆盖；
    // 最后一个核的实际数据量可能小于 blockLength，由 Kernel 侧按 totalLength 截断。
    const uint32_t blockLength = AlignUp(CeilDiv(totalLength, coreNum), ALIGN_NUM);
    // 数据量很小时按实际需要缩减核数，避免出现空核
    uint32_t blockDim = CeilDiv(totalLength, blockLength);
    if (blockDim == 0U) {
        blockDim = 1U;
    }

    // ---- 5. 核内切分：按 UB 容量计算单次处理元素个数 ------------------------
    uint32_t tileLength = static_cast<uint32_t>(ubSize / UB_BYTES_PER_ELEM);
    if (tileLength > MAX_TILE_LENGTH) {
        tileLength = MAX_TILE_LENGTH;
    }
    if (tileLength < MIN_TILE_LENGTH) {
        tileLength = MIN_TILE_LENGTH;
    }
    tileLength = AlignDown(tileLength, ALIGN_NUM);
    if (tileLength == 0U) {
        tileLength = ALIGN_NUM;
    }
    if (tileLength > blockLength) {
        tileLength = blockLength;  // blockLength 已 32B 对齐，可直接复用
    }

    // ---- 6. 保存 tiling 参数 ----------------------------------------------
    context->SetBlockDim(blockDim);
    context->SetTilingKey(1);  // 与 Kernel 侧 TILING_KEY_IS(1) 对应
    tiling.set_totalLength(totalLength);
    tiling.set_blockLength(blockLength);
    tiling.set_tileLength(tileLength);

    gert::TilingData *rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr) {
        OP_LOGE(context->GetNodeName(), "get raw tiling data failed");
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());

    // ---- 7. workspace：逐元素计算无需额外 workspace -------------------------
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        OP_LOGE(context->GetNodeName(), "get workspace size failed");
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
/**
 * @brief Shape 推导：逐元素映射，输出 shape 与输入完全一致
 * @note  仅接受 4 维输入，shape 形如 [N4, N3, N2, N1]
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "get shape pointer failed");
        return GRAPH_FAILED;
    }

    const size_t dimNum = xShape->GetDimNum();
    if (dimNum != 4U) {
        OP_LOGE(context->GetNodeName(), "input x must be 4-D like [N4, N3, N2, N1], but got %zu dims",
                dimNum);
        return GRAPH_FAILED;
    }
    for (size_t i = 0; i < dimNum; ++i) {
        if (xShape->GetDim(i) <= 0) {
            OP_LOGE(context->GetNodeName(), "dim %zu of input x must be positive, but got %ld", i,
                    static_cast<long>(xShape->GetDim(i)));
            return GRAPH_FAILED;
        }
    }

    *yShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导：输出 dtype 与输入一致（float16）
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const ge::DataType xDtype = context->GetInputDataType(0);
    if (xDtype != ge::DT_FLOAT16) {
        OP_LOGE(context->GetNodeName(), "only float16 is supported, but got dtype %d",
                static_cast<int32_t>(xDtype));
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, xDtype);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Atanh : public OpDef {
public:
    explicit Atanh(const char *name) : OpDef(name)
    {
        // 输入 x：4 维 float16，ND 格式
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 y：4 维 float16，ND 格式，shape 与 x 一致
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 shape 推导、dtype 推导与 tiling 函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 注册算子支持的 AI 处理器型号（按实际硬件增删 AddConfig）
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b")
            .AddConfig("ascend910_93")
            .AddConfig("ascend310p")
            .AddConfig("ascend310b");
    }
};
OP_ADD(Atanh);
}  // namespace ops
