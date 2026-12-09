/**
 * @file atanh.cpp
 * @brief atanh 算子 Host 侧实现
 *
 * 包含四部分:
 *  1. 算子原型注册（OpDef）: 输入 x / 输出 y，float16，ND 格式；
 *  2. Shape 推导（InferShape）: 输出 Shape 与输入一致；
 *  3. 数据类型推导（InferDataType）: 输出类型与输入一致；
 *  4. Tiling 实现（TilingFunc）: 多核切分、核内分块、Atanh 临时空间计算。
 *
 * 算子规格: 输入 x 为 4 维 [N4, N3, N2, N1] float16 ND，
 *           输出 y 与输入同 Shape、同类型，y = atanh(x)。
 */
#include <cstdint>
#include <vector>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/atanh_tiling.h"

namespace optiling {

// 32B 是 MTE 最小搬运单元，half 占 2 字节，搬运长度须为 16 个元素的整数倍
constexpr uint32_t ALIGN_NUM = 16;
// 单个 tile 的最大长度（元素个数）: 16384 * 2B = 32KB
constexpr uint32_t MAX_TILE_LENGTH = 16384;
// UB 中数据缓冲份数: inQueue 双缓冲(2) + outQueue 双缓冲(2)
constexpr uint32_t DATA_BUFFER_NUM = 4;
// 数据类型（float16）元素字节数
constexpr uint32_t DTYPE_SIZE = 2;

/**
 * @brief atanh 算子 Tiling 函数
 *
 * @param context Tiling 上下文
 * @return ge::GRAPH_SUCCESS 成功，ge::GRAPH_FAILED 失败
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 1. 获取平台信息: Vector 核数、UB 空间大小
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
    uint32_t coreNum = ascendcPlatform.GetCoreNum();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0) {
        return ge::GRAPH_FAILED;
    }

    // 2. 获取输入 Shape 与总元素数（4 维 [N4, N3, N2, N1]，逐元素计算）
    auto *inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &originShape = inputShape->GetOriginShape();
    int32_t dimNum = originShape.GetDimNum();
    if (dimNum <= 0 || dimNum > 8) {
        return ge::GRAPH_FAILED;
    }
    std::vector<int64_t> dims;
    uint64_t totalLength = 1;
    for (int32_t i = 0; i < dimNum; ++i) {
        int64_t dim = originShape.GetDim(i);
        if (dim < 0 || dim > static_cast<int64_t>(UINT32_MAX)) {
            return ge::GRAPH_FAILED;
        }
        uint64_t safeDim = (dim > 0) ? static_cast<uint64_t>(dim) : 1;
        if (totalLength > UINT64_MAX / safeDim) {
            return ge::GRAPH_FAILED;
        }
        dims.push_back(dim);
        totalLength *= (dim > 0) ? static_cast<uint64_t>(dim) : 0;
    }

    // 3. 总长度向上对齐到 32B（16 元素），满足 MTE 搬运对齐要求
    uint64_t alignedLength = (totalLength + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
    if (alignedLength > UINT32_MAX) {
        // 单核数据长度以 uint32_t 承载，超出则不支持
        return ge::GRAPH_FAILED;
    }

    // 4. 选择 tile 长度: 双缓冲数据空间 + Atanh 临时空间 <= UB
    uint32_t tileLength = 0;
    uint32_t tmpBufferSize = 0;
    for (uint32_t candidate = MAX_TILE_LENGTH; candidate >= ALIGN_NUM; candidate /= 2) {
        uint64_t dataBytes = DATA_BUFFER_NUM * static_cast<uint64_t>(candidate) * DTYPE_SIZE;
        if (dataBytes >= ubSize) {
            continue;
        }
        // 计算 candidate 个元素时 Atanh 接口所需的临时空间范围
        std::vector<int64_t> tileShapeVec = {static_cast<int64_t>(candidate)};
        ge::Shape tileShape(tileShapeVec);
        uint32_t maxTmpSize = 0;
        uint32_t minTmpSize = 0;
        AscendC::GetAtanhMaxMinTmpSize(tileShape, DTYPE_SIZE, false, maxTmpSize, minTmpSize);
        uint64_t remainUb = ubSize - dataBytes;
        uint32_t tmpSize = (maxTmpSize < remainUb) ? maxTmpSize : static_cast<uint32_t>(remainUb);
        if (tmpSize >= minTmpSize) {
            tileLength = candidate;
            tmpBufferSize = tmpSize;
            break;
        }
    }
    if (tileLength == 0) {
        // UB 空间不足，无可用 tile 长度
        return ge::GRAPH_FAILED;
    }
    if (tmpBufferSize == 0) {
        // Atanh 接口不需要临时空间时，保留最小空间满足接口入参要求
        tmpBufferSize = 32;
    }

    // 5. 多核切分: 每个核处理 baseLen 个元素，最后一个核承接余数
    //    baseLen 与 lastCoreExtraLen 均为 16 元素（32B）对齐
    uint64_t baseLen = alignedLength / coreNum / ALIGN_NUM * ALIGN_NUM;
    uint64_t lastCoreExtraLen = alignedLength - baseLen * coreNum;

    // 6. 写入 TilingData
    auto *tiling = context->GetTilingData<AtanhTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->coreNum = coreNum;
    tiling->blockLength = static_cast<uint32_t>(baseLen);
    tiling->lastCoreExtraLen = static_cast<uint32_t>(lastCoreExtraLen);
    tiling->tileLength = tileLength;
    tiling->tmpBufferSize = tmpBufferSize;

    // 7. 设置启动核数与 workspace
    context->SetSimdNumBlocks(coreNum);
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

/**
 * @brief Shape 推导: 输出 Shape 与输入 Shape 一致
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    *yShape = *xShape;
    return GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导: 输出类型与输入类型一致
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

/**
 * @brief atanh 算子原型定义与注册
 *
 * 算子类型名: Atanh（CANN 算子命名习惯为大驼峰，内核入口函数名为 atanh）
 */
class Atanh : public OpDef {
public:
    explicit Atanh(const char *name) : OpDef(name)
    {
        // 输入 x: float16, ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 y: float16, ND, 与输入同 Shape
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b"); // 构建目标芯片，与 CMake 的 ASCEND_SOC_SERIES 保持一致
    }
};

OP_ADD(Atanh);

} // namespace ops
