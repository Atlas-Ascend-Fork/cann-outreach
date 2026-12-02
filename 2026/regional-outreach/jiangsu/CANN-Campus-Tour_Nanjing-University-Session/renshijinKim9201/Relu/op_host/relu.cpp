/**
 * @file relu.cpp
 * @brief Relu 算子 Host 侧实现
 *
 * 包含三部分：
 *   1) TilingFunc：按 4 维 ND shape 展平出 totalLength，切分核、切分 tile，写入 TilingData
 *   2) InferShape / InferDataType：输出与输入同 shape、同 dtype
 *   3) OpDef：注册算子原型（1 输入、1 输出，float16 / ND）
 */
#include "relu_tiling.h"

#include <cstdint>
#include <cstddef>

#include "register/op_def_registry.h"
#include "platform/platform_ascendc.h"

namespace {
// 兜底 UB 容量：Ascend 910B 系列单核 UB 为 192KB，查询失败时使用该值
constexpr uint64_t DEFAULT_UB_SIZE_BYTES = 192ULL * 1024ULL;
}  // namespace

namespace optiling {

/**
 * @brief 查询 UB 容量（Byte）
 * @note  通过 PlatformAscendC 从平台信息中读取，避免把 UB 大小写死；
 *        查询失败时退回 910B 的默认值。
 */
static uint64_t GetUbSize(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    }
    if (ubSize == 0) {
        ubSize = DEFAULT_UB_SIZE_BYTES;
    }
    return ubSize;
}

/**
 * @brief 把 4 维（任意维）ND shape 按连续存储展平成一维，返回元素总数
 * @note  只做展平，不做 stride / 非连续搬运；空 shape（标量）按 1 个元素处理
 */
static uint32_t CalcFlattenLength(const gert::StorageShape* storageShape)
{
    if (storageShape == nullptr) {
        return 0;
    }
    const gert::Shape& shape = storageShape->GetStorageShape();
    uint64_t total = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t dim = shape.GetDim(i);
        if (dim < 0) {
            return 0;  // 动态 shape 不支持，交由框架在运行期确定
        }
        total *= static_cast<uint64_t>(dim);
    }
    if (total == 0) {
        return 0;
    }
    // 单核一次调度无法处理超过 2^32 个元素的张量，超出时截断（实际场景不会出现）
    if (total > 0xFFFFFFFFULL) {
        total = 0xFFFFFFFFULL;
    }
    return static_cast<uint32_t>(total);
}

/**
 * @brief 计算每个 tile 的长度
 *
 * UB 内存预算：
 *   一个 tile 需要「输入本地张量 + 输出本地张量」，Double Buffer 下共 2 * BUFFER_NUM 块；
 *   总占用不得超过 UB 的 3/4，因此单块可用字节数为：
 *       (UB * 3/4 - 预留) / (2 * BUFFER_NUM)
 *   再向下按 32B 对齐，即得到 tileLength（float16 下 32B = 16 个元素）。
 *
 * @param ubSize      UB 总容量（Byte）
 * @param blockLength 每核元素个数
 * @return 单 tile 元素个数（保证 32B 对齐且不超过 UB 3/4 预算）
 */
static uint32_t CalcTileLength(uint64_t ubSize, uint32_t blockLength)
{
    // 1) 硬约束：不超过 UB 的 3/4
    uint64_t budgetBytes = ubSize * RELU_UB_BUDGET_NUM / RELU_UB_BUDGET_DEN;
    // 2) 预留一部分，避免与框架内部占用冲突
    uint64_t usableBytes = (budgetBytes > RELU_UB_RESERVED_BYTES) ? (budgetBytes - RELU_UB_RESERVED_BYTES)
                                                                  : (budgetBytes / 2);
    // 3) 输入 + 输出 两个队列，各 Double Buffer
    uint64_t perBufferBytes = usableBytes / (2 * RELU_BUFFER_NUM);
    // 4) 按 32B 向下对齐（保证 InitBuffer 的申请长度合法）
    perBufferBytes = perBufferBytes / RELU_UB_ALIGN_BYTES * RELU_UB_ALIGN_BYTES;

    uint32_t tileLength = static_cast<uint32_t>(perBufferBytes / RELU_DTYPE_BYTES);
    if (tileLength < RELU_UB_ALIGN_NUM) {
        tileLength = RELU_UB_ALIGN_NUM;  // 至少一个 32B
    }

    // 5) 每核数据本来就很少时，tile 不必开得比数据还大
    uint32_t alignedBlockLength = (blockLength + RELU_UB_ALIGN_NUM - 1) / RELU_UB_ALIGN_NUM * RELU_UB_ALIGN_NUM;
    if (alignedBlockLength == 0) {
        alignedBlockLength = RELU_UB_ALIGN_NUM;
    }
    if (tileLength > alignedBlockLength) {
        tileLength = alignedBlockLength;
    }
    return tileLength;
}

/**
 * @brief Tiling 主函数
 *
 * 分核策略（三条硬约束）：
 *   ① 每核长度向上取整：blockLength = ceil(totalLength / coreNum)
 *   ② 最后一个核只处理余量；且不允许有空核、不允许重复计算
 *   ③ 为了让 ①② 同时成立，按 blockLength 反推实际核数：
 *          realCoreNum = ceil(totalLength / blockLength)
 *      该式天然满足 (realCoreNum - 1) * blockLength < totalLength，
 *      即每个核都能分到数据，最后一个核处理 totalLength - (realCoreNum - 1) * blockLength 个。
 */
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // ---- ① 4 维 ND shape 连续展平 ----
    const gert::StorageShape* xShape = context->GetInputShape(0);
    uint32_t totalLength = CalcFlattenLength(xShape);
    if (totalLength == 0) {
        // 空张量：不启动任何核，直接返回（Kernel 侧 coreLength == 0 会立即退出）
        tiling->totalLength = 0;
        tiling->blockLength = 1;
        tiling->tileLength = RELU_UB_ALIGN_NUM;
        tiling->tileNum = 0;
        context->SetBlockDim(1);
        size_t* workspace = context->GetWorkspaceSizes(1);
        if (workspace != nullptr) {
            workspace[0] = 0;
        }
        return ge::GRAPH_SUCCESS;
    }

    // ---- ② 定核数：数据少时自动缩核，避免出现空核 ----
    uint32_t coreNum = RELU_MAX_CORE_NUM;
    if (totalLength < coreNum) {
        coreNum = totalLength;  // 每个核至少 1 个元素
    }
    if (coreNum == 0) {
        coreNum = 1;
    }

    // ---- ③ 每核长度向上取整 ----
    uint32_t blockLength = (totalLength + coreNum - 1) / coreNum;
    if (blockLength == 0) {
        blockLength = 1;
    }

    // ---- ④ 反推实际核数：保证无空核、无重复计算 ----
    uint32_t realCoreNum = (totalLength + blockLength - 1) / blockLength;
    if (realCoreNum == 0) {
        realCoreNum = 1;
    }

    // ---- ⑤ 按 UB 容量（不超过 3/4）推算 tile 长度 ----
    uint64_t ubSize = GetUbSize(context);
    uint32_t tileLength = CalcTileLength(ubSize, blockLength);
    uint32_t tileNum = (blockLength + tileLength - 1) / tileLength;

    // ---- ⑥ 写回 TilingData 并设置 blockDim ----
    tiling->totalLength = totalLength;
    tiling->blockLength = blockLength;
    tiling->tileLength = tileLength;
    tiling->tileNum = tileNum;

    context->SetBlockDim(realCoreNum);

    // 本算子不需要 workspace
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace != nullptr) {
        workspace[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

/**
 * @brief 形状推导：输出与输入完全一致（逐元素算子）
 */
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导：输出与输入同 dtype（float16）
 */
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const ge::DataType inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

/**
 * @brief Relu 算子原型定义
 *        1 输入（x）、1 输出（y），float16，ND 格式，4 维 shape
 */
class Relu : public OpDef {
public:
    explicit Relu(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 目标 SoC；如需支持其他型号，按同样方式追加 AddConfig
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Relu);

}  // namespace ops
