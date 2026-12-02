/*!
 * \file relu_tiling.cpp
 * \brief Relu算子的tiling(分块)策略实现
 *
 * Tiling逻辑：
 * 1. 查询平台信息（AI Core数量、UB大小）；
 * 2. 校验shape（输入输出均须为4维ND）与数据类型（仅支持float16），
 *    并获取总元素个数；
 * 3. 核切分：blockFactor = ceil(totalNum / coreNum)，实际用核数
 *    usedCoreNum = ceil(totalNum / blockFactor)，尽量用满核且每核任务接近均分；
 * 4. UB切分：输入队列(BUFFER_NUM=2) + 输出队列(BUFFER_NUM=2) + 全0向量(1)
 *    共5块UB buffer，ubFactor = floorAlign(floor(ubSize / 2B / 5), 向量单元)；
 * 5. 设置tiling key（float16对应mode 0）并返回。
 */

#include <string>

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/relu_tiling_data.h"
#include "../op_kernel/relu_tiling_key.h"

namespace optiling {

// 矢量系统缓冲区大小为0（本算子不使用workspace）
constexpr uint32_t WS_SYS_SIZE = 0U;
// 输入shape的维度限制为4
constexpr int32_t DIMS_LIMIT = 4;

// UB切分时考虑的最大同时使用的ub tensor数量：
// 输入队列2块 + 输出队列2块 + 全0向量1块 = 5块
constexpr int64_t BUFFER_NUM = 5;
// float16每个元素占2字节
constexpr int64_t TYPE_SIZE = 2;

// Relu编译信息结构体
struct ReluCompileInfo {};

// 标量形状常量{1}
static const gert::Shape g_vec_1_shape = {1};

/*!
 * \brief 确保标量shape转换为{1}以保持一致性
 *
 * \param in_shape 要检查的输入shape
 * \return 如果输入是标量则返回{1}，否则返回原shape的引用
 */
inline const gert::Shape& EnsureNotScalar(const gert::Shape& in_shape)
{
    if (in_shape.IsScalar()) {
        return g_vec_1_shape;
    }
    return in_shape;
}

/*!
 * \brief 获取平台信息，包括UB大小和AI Core数量
 *
 * \param context 指向tiling上下文的指针
 * \param ubSize 输出参数：UB大小(字节)
 * \param coreNum 输出参数：可用AI Core数量
 */
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 获取平台信息指针
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    // 创建AscendC平台对象
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    // 获取AI Core数量
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    // 获取UB大小
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 从输入输出张量获取shape和属性信息
 *
 * 校验规则：
 * - 输入x、输出y均须为4维；
 * - 输出shape已知时须与输入一致；
 * - 数据类型仅支持float16；
 * - 总元素个数须大于0。
 *
 * \param context 指向tiling上下文的指针
 * \param totalIdx 输出参数：要处理的总元素数量
 */
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx)
{
    // 获取输入x的shape信息
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());

    // 获取输出y的shape信息
    auto outY = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outY);
    auto outShapeY = EnsureNotScalar(outY->GetStorageShape());

    // shape校验：确保输入输出都是4维
    OP_CHECK_IF(inputShapeX.GetDimNum() != DIMS_LIMIT || outShapeY.GetDimNum() != DIMS_LIMIT,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "x, y",
                    (std::to_string(inputShapeX.GetDimNum()) + "D, " + std::to_string(outShapeY.GetDimNum()) + "D")
                        .c_str(),
                    "inputx and outputy must all be 4D"),
                return ge::GRAPH_FAILED);

    // 输出shape已知时，须与输入shape一致
    for (size_t i = 0; i < static_cast<size_t>(DIMS_LIMIT); ++i) {
        int64_t xDim = inputShapeX.GetDim(i);
        int64_t yDim = outShapeY.GetDim(i);
        if (xDim >= 0 && yDim >= 0 && xDim != yDim) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "x, y",
                                                   (std::to_string(xDim) + ", " + std::to_string(yDim)).c_str(),
                                                   "inputx and outputy shapes must match");
            return ge::GRAPH_FAILED;
        }
    }

    // 获取shape的维度值（总元素数）
    totalIdx = inputShapeX.GetShapeSize();
    OP_CHECK_IF(totalIdx <= 0, OP_LOGE(context, "total element num must be positive"), return ge::GRAPH_FAILED);

    // 数据类型校验：仅支持float16
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    if (dataType != ge::DT_FLOAT16) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x",
                                              Ops::Base::ToString(dataType).c_str(), "dtype must be float16");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 获取算子执行所需的工作空间大小
 *
 * Relu算子不需要额外工作空间，大小设置为0。
 *
 * \param context 指向tiling上下文的指针
 */
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    // 获取工作空间大小数组
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief Relu算子的主tiling函数（tiling分发入口）
 *
 * \param context 指向tiling上下文的指针
 * \return 如果成功计算tiling策略则返回ge::GRAPH_SUCCESS
 */
static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2、获取shape、属性信息
    int64_t totalIdx;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalIdx) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // 3、获取WorkspaceSize信息
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    // 4、设置tiling信息
    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 初始化tiling数据为0
    OP_CHECK_IF(memset_s(tiling, sizeof(ReluTilingData), 0, sizeof(ReluTilingData)) != EOK,
                OP_LOGE(context, "Failed to set tiling data"), return ge::GRAPH_FAILED);

    // 优先做核切分，尽量用更多的核并行计算
    // blockFactor：每个核基础段处理的元素数（向上取整，保证总数据被完整覆盖）
    tiling->totalNum = totalIdx;
    tiling->blockFactor = Ops::Base::CeilDiv(totalIdx, coreNum);
    // 实际用核数：数据量小于核数时不会启动多余的空核
    int64_t usedCoreNum = Ops::Base::CeilDiv(totalIdx, tiling->blockFactor);

    // 计算ub切分：5块ub tensor（输入2 + 输出2 + 全0向量1），按向量单元对齐
    int64_t ubCanUse = static_cast<int64_t>(ubSize);
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);
    tiling->ubFactor = Ops::Base::FloorAlign(Ops::Base::FloorDiv((ubCanUse / TYPE_SIZE), BUFFER_NUM), ubBlockSize);

    // 设置使用的AI Core数量
    context->SetBlockDim(usedCoreNum);

    // 设置tiling key（float16使用mode 0）
    uint64_t tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 解析Relu算子的tiling信息
 *
 * 模型加载期间调用；Relu不使用静态tiling，直接返回成功。
 *
 * \param context 指向tiling解析上下文的指针
 * \return ge::GRAPH_SUCCESS
 */
static ge::graphStatus TilingParseForRelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口：将tiling函数、tiling解析函数和编译信息注册到系统中
IMPL_OP_OPTILING(Relu).Tiling(ReluTilingFunc).TilingParse<ReluCompileInfo>(TilingParseForRelu);
} // namespace optiling
