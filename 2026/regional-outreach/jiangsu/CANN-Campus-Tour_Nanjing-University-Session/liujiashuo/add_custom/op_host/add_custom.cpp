/**
 * add_custom 算子 Host 侧实现
 *
 * 功能：z = x + y（逐元素加法）
 * 输入：x、y，均为 2 维 float16 ND 张量，shape 形如 [N2, N1]
 * 输出：z，与 x/y 同 shape、同数据类型（float16）
 *
 * 本文件包含三部分：
 *   1. TilingData 定义与注册（供 Kernel 侧读取）
 *   2. TilingFunc  tiling 计算（元素总数、单核处理量、迭代次数等）
 *   3. InferShape  形状推导（校验输入维度一致并推导输出 shape）
 */
#include <cstring>

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace optiling {

// N2/N1 维度索引定义
constexpr size_t N2_INDEX = 0;
constexpr size_t N1_INDEX = 1;
constexpr size_t DIM_NUM = 2;

const uint32_t ONE_THOUSAND_AND_EIGHTY_EIGHT = 128;  // 一维分片最大粒度
const uint32_t TOTAL_LENGTH_ALIGN = 32 * 1024;       // 总计算量对齐基数（32KB）
const uint32_t TILE_NUM_ALIGN = 32;                  // 单核 tile 数量对齐基数

/**
 * @brief TilingData 结构定义：Host 侧计算后写入，Kernel 侧按相同结构读取
 *        totalLength   : 输入总元素个数（N2 * N1）
 *        calculateCount : 单核每次迭代处理元素个数上限（对齐后）
 *        totalCount    : 单核需要处理的元素个数
 *        blockDim     : 单核处理该算子所需的数据块大小（字节）
 *        loopCount     : 单核迭代次数
 *        tileNumPerBlock: 单核单迭代处理的 tile 数（上限 ONE_THOUSAND_AND_EIGHTY_EIGHT）
 *        usedCoreNum   : 实际参与计算的核数
 *        totalTileNum  : 全局 tile 总数（totalLength / calculateCount 向上取整）
 */
BEGIN_TILING_DATA_DEF(addCustomTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength);
TILING_DATA_FIELD_DEF(uint32_t, calculateCount);
TILING_DATA_FIELD_DEF(uint32_t, totalCount);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, loopCount);
TILING_DATA_FIELD_DEF(uint32_t, tileNumPerBlock);
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, totalTileNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(add_custom, addCustomTilingData)

/**
 * @brief tiling 计算：根据输入元素总数与芯片核数，计算每个核的处理规模
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    OP_TILING_CHECK(context == nullptr,
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(context->GetInputShape(0) == nullptr,
                    return ge::GRAPH_FAILED);

    uint32_t totalLength = 0;
    uint32_t tileNumPerBlock = 0;
    uint32_t totalTileNum = 0;
    uint32_t calculateCount = 0;
    uint32_t totalCount = 0;
    uint32_t usedCoreNum = 0;
    uint32_t loopCount = 0;

    // 1. 校验输入维度：x、y 必须为 2 维，且 N2、N1 相同
    auto xShape = context->GetInputShape(0)->GetStorageShape();
    auto yShape = context->GetInputShape(1)->GetStorageShape();
    OP_TILING_CHECK(xShape.GetDimNum() != DIM_NUM, return ge::GRAPH_FAILED);
    OP_TILING_CHECK(yShape.GetDimNum() != DIM_NUM, return ge::GRAPH_FAILED);
    OP_TILING_CHECK(xShape.GetDim(N1_INDEX) != yShape.GetDim(N1_INDEX),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(xShape.GetDim(N2_INDEX) != yShape.GetDim(N2_INDEX),
                    return ge::GRAPH_FAILED);

    // 2. 计算总元素个数 N2 * N1
    totalLength = static_cast<uint32_t>(xShape.GetDim(N2_INDEX)) *
                  static_cast<uint32_t>(xShape.GetDim(N1_INDEX));

    // 3. 单核每次迭代处理元素个数上限：
    //    取 128 与 calculateCount 中较小者，并保证不超过总元素个数
    calculateCount = std::min(totalLength, ONE_THOUSAND_AND_EIGHTY_EIGHT);

    // 4. 全局 tile 数（向上取整）
    totalTileNum = (totalLength + calculateCount - 1) / calculateCount;

    // 5. 获取芯片核数信息
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicCoreNum = ascendcPlatform.GetCoreNumAic();

    // 6. 均分各核处理规模，单核计算量向上对齐到 32KB
    usedCoreNum = std::min(totalTileNum, aicCoreNum);
    uint32_t tileNumPerCore = (totalTileNum + usedCoreNum - 1) / usedCoreNum;
    uint32_t totalCoreTileNum = tileNumPerCore * calculateCount;
    totalCount = ((totalCoreTileNum + TOTAL_LENGTH_ALIGN - 1) / TOTAL_LENGTH_ALIGN) * TOTAL_LENGTH_ALIGN;
    if (totalCount > totalLength) {
        totalCount = totalLength;  // 尾块截断到实际长度
    }

    // 7. 计算迭代次数与数据块大小
    loopCount = (totalCount + calculateCount - 1) / calculateCount;
    tileNumPerBlock = std::min(tileNumPerCore, ONE_THOUSAND_AND_EIGHTY_EIGHT);
    blockDim = tileNumPerBlock * calculateCount * static_cast<uint32_t>(sizeof(float16));

    // 8. 写入 tiling 数据与核数
    auto tilingData = context->GetTilingData<addCustomTilingData>();
    OP_TILING_CHECK(tilingData == nullptr, return ge::GRAPH_FAILED);
    tilingData->set_totalLength(totalLength);
    tilingData->set_calculateCount(calculateCount);
    tilingData->set_totalCount(totalCount);
    tilingData->set_blockDim(blockDim);
    tilingData->set_loopCount(loopCount);
    tilingData->set_tileNumPerBlock(tileNumPerBlock);
    tilingData->set_usedCoreNum(usedCoreNum);
    tilingData->set_totalTileNum(totalTileNum);
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0);

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 算子注册入口：注册 tiling 函数、shape 推导与数据类型推导
 */
class AddCustomInfer : public ge::OpDefRegistryBase
{
public:
    AddCustomInfer()
    {
        tilingFunction_ = TilingFunc;
        inferShapeFn_ = InferShape;
        inferDataTypeFn_ = InferDataType;
    }
};

REGISTER_OPAQUE(addCustomInfer)

}  // namespace optiling

namespace ge {

/**
 * @brief 形状推导：输出 z 的 shape 与输入 x 一致，并校验维度合法
 */
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    OP_INFER_CHECK(context == nullptr, return ge::GRAPH_FAILED);
    OP_INFER_CHECK(context->GetInputShape(0) == nullptr, return ge::GRAPH_FAILED);
    OP_INFER_CHECK(context->GetInputShape(1) == nullptr, return ge::GRAPH_FAILED);
    OP_INFER_CHECK(context->GetOutputShape(0) == nullptr, return ge::GRAPH_FAILED);

    auto xShape = context->GetInputShape(0)->GetStorageShape();
    auto yShape = context->GetInputShape(1)->GetStorageShape();
    OP_INFER_CHECK(xShape.GetDimNum() != DIM_NUM, return ge::GRAPH_FAILED);
    OP_INFER_CHECK(yShape.GetDimNum() != DIM_NUM, return ge::GRAPH_FAILED);
    OP_INFER_CHECK(xShape.GetDim(N1_INDEX) != yShape.GetDim(N1_INDEX),
                    return ge::GRAPH_FAILED);
    OP_INFER_CHECK(xShape.GetDim(N2_INDEX) != yShape.GetDim(N2_INDEX),
                    return ge::GRAPH_FAILED);

    context->GetOutputShape(0)->SetDim(N2_INDEX, xShape.GetDim(N2_INDEX));
    context->GetOutputShape(0)->SetDim(N1_INDEX, xShape.GetDim(N1_INDEX));
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导：输出 z 与输入 x 的数据类型一致（float16）
 */
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    OP_INFER_CHECK(context == nullptr, return ge::GRAPH_FAILED);
    OP_INFER_CHECK(context->GetInputDataType(0) == ge::DT_UNINIT, return ge::GRAPH_FAILED);
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge