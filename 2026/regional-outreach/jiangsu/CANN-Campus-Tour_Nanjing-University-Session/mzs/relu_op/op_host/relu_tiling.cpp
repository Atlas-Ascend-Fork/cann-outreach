/**
 * relu Tiling 实现
 * 计算分核参数、每次迭代处理元素数、尾部处理
 */

#include "register/tiling_data_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "common/common_utils.h"

using namespace ge;
using namespace tiling;

namespace ops {

class ReluTiling : public TilingContext {
public:
    explicit ReluTiling(const std::string& name) : TilingContext(name) {}

    ge::graphStatus InferShape(gert::InferShapeContext* context) const override
    {
        const gert::Shape* x_shape = context->GetInputShape(0);
        gert::Shape* z_shape = context->GetOutputShape(0);
        *z_shape = x_shape->GetRoundShape();
        return GRAPH_SUCCESS;
    }

    ge::graphStatus InferDataType(gert::InferDataTypeContext* context) const override
    {
        const ge::DataType x_dtype = context->GetInputDataType(0);
        context->SetOutputDataType(0, x_dtype);
        return GRAPH_SUCCESS;
    }

    ge::graphStatus TilingFunc(gert::TilingContext* context) const override
    {
        // 获取输入 shape
        const gert::Shape* x_shape = context->GetInputShape(0)->GetOriginShape();

        // 检查是否为 4 维
        if (x_shape->GetDimNum() != 4) {
            OP_TILING_CHECK("Relu only supports 4D shape", return ge::GRAPH_FAILED);
        }

        // 获取维度大小
        int64_t n1 = x_shape->GetDim(3);  // 最后一维
        int64_t n2 = x_shape->GetDim(2);
        int64_t n3 = x_shape->GetDim(1);
        int64_t n4 = x_shape->GetDim(0);  // 第一维
        int64_t totalElements = n1 * n2 * n3 * n4;

        // 获取平台信息
        auto ascendcPlatform = platform_ascendc::PlatformAscendc(context->GetNodeInfo());
        uint64_t coreNum = ascendcPlatform.GetCoreNum();

        // 计算每个核处理的元素数
        uint64_t calcEltsPerCore = totalElements / coreNum;
        uint64_t tailEltsPerCore = totalElements % coreNum;

        // 如果每个核处理的元素数为 0，调整分配
        if (calcEltsPerCore == 0) {
            calcEltsPerCore = 1;
            tailEltsPerCore = totalElements - coreNum;
        }

        // 设置 tiling 参数
        context->SetBlockDim(coreNum);

        // 构建 tiling 数据
        ReluTilingData* tilingData =
            context->GetRawTilingData()->GetData<ReluTilingData>();

        tilingData->calcEltsPerCore = calcEltsPerCore;
        tilingData->tailEltsPerCore = tailEltsPerCore;
        tilingData->coreNum = coreNum;

        // 计算每个 block 内的处理参数
        // 使用 32*1024 作为单次处理上限（可根据 UB 大小调整）
        uint64_t maxCapacity = 32 * 1024;  // 32K elements
        uint64_t calcEltsPerBlock = std::min(calcEltsPerCore, maxCapacity);
        uint64_t tailEltsPerBlock = tailEltsPerCore;

        tilingData->calcEltsPerBlock = calcEltsPerBlock;
        tilingData->tailEltsPerBlock = tailEltsPerBlock;
        tilingData->blockNum = 1;
        tilingData->blockIdx = 0;

        // 计算 repeat 次数和单次处理元素数
        // 按 128 字节对齐（64 个 half）
        uint64_t singleRepeatElementNum = 64;  // 每次处理 64 个元素
        int64_t repeatTimes = (calcEltsPerBlock + singleRepeatElementNum - 1) / singleRepeatElementNum;

        tilingData->repeatTimes = repeatTimes;
        tilingData->singleRepeatElementNum = singleRepeatElementNum;

        // 处理尾部元素
        int64_t tailElemNum = calcEltsPerBlock % singleRepeatElementNum;
        if (tailElemNum == 0 && calcEltsPerBlock > 0) {
            tailElemNum = singleRepeatElementNum;
        }
        tilingData->tailElemNum = tailElemNum;
        tilingData->hasTail = (tailEltsPerCore > 0 || tailElemNum != singleRepeatElementNum);

        return GRAPH_SUCCESS;
    }
};

// 注册 Tiling 函数
REG_TILING_FUNC(ReluTiling, TilingFn::TilingFunc2);

} // namespace ops