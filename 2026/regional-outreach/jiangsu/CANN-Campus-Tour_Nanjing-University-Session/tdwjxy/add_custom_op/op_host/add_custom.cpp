#include <algorithm>
#include <cstdint>
#include <limits>

#include "add_custom_tiling.h"  // 共享 TilingData（官方要求放在 op_kernel 下，供在线编译打包）
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
// 核内单块搬移/计算的最大元素数，必须与 op_kernel/add_custom.cpp 中 TILE_LENGTH 一致。
// 2048 个 half = 4096 字节，是 32 字节（data block）的整数倍。
constexpr uint32_t TILE_LENGTH = 2048;
// 每核至少处理的元素数，用于限制核数，避免过度切分
constexpr uint32_t MIN_LEN_PER_CORE = 2048;
// 核数硬上限
constexpr uint32_t MAX_BLOCK_DIM = 64;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // ---- 空指针与入参校验 ----
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::StorageShape *yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 仅支持 2 维 ND，且两输入 shape 一致
    const gert::Shape &xStorage = xShape->GetStorageShape();
    const gert::Shape &yStorage = yShape->GetStorageShape();
    if (xStorage.GetDimNum() != 2 || yStorage.GetDimNum() != 2 ||
        xStorage.GetDim(0) != yStorage.GetDim(0) || xStorage.GetDim(1) != yStorage.GetDim(1)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rows = xStorage.GetDim(0);
    const int64_t cols = xStorage.GetDim(1);
    constexpr int64_t kMaxElements = std::numeric_limits<uint32_t>::max();
    if (rows < 0 || cols < 0 || (cols != 0 && rows > kMaxElements / cols)) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t totalLength = static_cast<uint32_t>(rows * cols);  // N2 * N1
    if (totalLength == 0) {
        return ge::GRAPH_FAILED;
    }

    // ---- 获取平台核数 ----
    auto *platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);
    uint32_t availableBlocks = platform.GetCoreNumAiv();  // 矢量算子使用 AIV 核
    if (availableBlocks == 0) {
        return ge::GRAPH_FAILED;
    }

    // ---- 计算 blockDim：按数据量与每核最小处理量切分，不超硬件核数与上限 ----
    uint32_t blockDim = 1U + (totalLength - 1U) / MIN_LEN_PER_CORE;  // 向上取整
    blockDim = std::min(blockDim, availableBlocks);
    blockDim = std::min(blockDim, MAX_BLOCK_DIM);
    blockDim = std::max(blockDim, 1U);

    // 本算子不需要额外 GM workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;

    // ---- 下发 TilingData（标准 C++ 结构体，官方《使用标准C++语法定义Tiling结构体》写法）----
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = totalLength;
    tiling->tileLength = TILE_LENGTH;  // 核内块长度（元素数），与 Kernel 侧 TILE_LENGTH 语义一致

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);  // 单一实现分支，TilingKey 固定为 0
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 输出 shape 与输入 x 一致（入图场景）
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr || xShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const auto *yShape = context->GetInputShape(1);
    if (!yShape || yShape->GetDimNum() != 2) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 2; ++i) {
        const auto a = xShape->GetDim(i);
        const auto b = yShape->GetDim(i);
        if (a >= 0 && b >= 0 && a != b) return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 输出数据类型跟随输入 x（入图场景）
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto inputDataType = context->GetInputDataType(0);
    return context->SetOutputDataType(0, inputDataType);
}
}  // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：float16 / ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 y：float16 / ND
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z：float16 / ND
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 入图场景的 Shape/DataType 推导
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        // 关联 Tiling 函数并注册支持的昇腾 AI 处理器型号（与 CMake 的 ASCEND_COMPUTE_UNIT 一致）
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
// 注册算子类型 AddCustom（全工程仅此一处注册）
OP_ADD(AddCustom);
}  // namespace ops
