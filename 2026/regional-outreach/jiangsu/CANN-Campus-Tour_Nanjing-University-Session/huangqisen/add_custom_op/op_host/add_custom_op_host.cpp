#include "add_custom_tiling.h"
#include "register/op_kernel.h"
#include "register/tiling_data.h"
#include "acl/acl_base.h"

using namespace Register;
using namespace Ge;
using namespace Optiling;

namespace add_custom {

class AddCustomOp {
public:
    AddCustomOp() {}
    ~AddCustomOp() {}

    // 推断输出 Shape 与输入相同
    static ge::graphStatus InferShape(gert::InferShapeContext *context)
    {
        const gert::Shape *xShape = context->GetInputShape(0);
        const gert::Shape *yShape = context->GetInputShape(1);
        if (xShape == nullptr || yShape == nullptr) {
            return ge::GRAPH_FAILED;
        }

        // 校验 x 和 y 的 shape 一致
        if (xShape->GetDimNum() != yShape->GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < xShape->GetDimNum(); i++) {
            if (xShape->GetDim(i) != yShape->GetDim(i)) {
                return ge::GRAPH_FAILED;
            }
        }

        gert::Shape *outputShape = context->GetOutputShape(0);
        outputShape->SetDimNum(xShape->GetDimNum());
        for (size_t i = 0; i < xShape->GetDimNum(); i++) {
            outputShape->SetDim(i, xShape->GetDim(i));
        }
        return ge::GRAPH_SUCCESS;
    }

    // 推断输出数据类型与输入一致
    static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
    {
        const ge::DataType xType = context->GetInputDataType(0);
        const ge::DataType yType = context->GetInputDataType(1);
        if (xType != yType) {
            return ge::GRAPH_FAILED;
        }
        context->SetOutputDataType(0, xType);
        return ge::GRAPH_SUCCESS;
    }
};

// Tiling 函数：根据输入 shape 计算 tile 参数
static ge::graphStatus AddCustomTilingFunc(gert::TilingContext *context)
{
    AddCustomTilingInfo *tiling = reinterpret_cast<AddCustomTilingInfo *>(
        context->GetTilingData());

    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 获取输入 shape
    const gert::Shape *xShape = context->GetInputShape(0)->GetOriginShape();
    if (xShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    uint64_t N2 = xShape->GetDim(0);
    uint64_t N1 = xShape->GetDim(1);

    tiling->N2 = N2;
    tiling->N1 = N1;

    // 单核每次处理的数据量（以 half 为单位）
    uint32_t singleCoreSize = TILE_BLOCK_FACTOR * UB_BLOCK_SIZE;

    // 每个核处理的总数据量
    uint64_t totalSize = N2 * N1;
    uint32_t totalRepeatTime = static_cast<uint32_t>((totalSize + singleCoreSize - 1) / singleCoreSize);
    uint32_t realInputSize = static_cast<uint32_t>(
        (totalSize > singleCoreSize) ? singleCoreSize : totalSize);

    tiling->singleCoreSize = singleCoreSize;
    tiling->totalRepeatTime = totalRepeatTime;
    tiling->realInputSize = realInputSize;

    // 设置核数
    uint32_t coreNum = static_cast<uint32_t>(RtsGetCoreNum());
    if (coreNum == 0) {
        coreNum = 1;
    }

    // 限制 repeat 次数不超过核数的合理倍数
    if (totalRepeatTime > coreNum * MAX_REPEAT_PER_CORE) {
        totalRepeatTime = coreNum * MAX_REPEAT_PER_CORE;
    }

    tiling->totalRepeatTime = totalRepeatTime;
    tiling->coreNum = coreNum;

    // 设置 Tiling key 用于缓存
    context->SetBlockDim(tiling->coreNum);

    return ge::GRAPH_SUCCESS;
}

// 注册算子
static ge::graphStatus AddCustomCheck(gert::OpCheckContext *context)
{
    // 校验输入数量
    if (context->GetInputSize() != 2) {
        return ge::GRAPH_FAILED;
    }
    // 校验输出数量
    if (context->GetOutputSize() != 1) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace add_custom

// 算子注册
REGISTER_OPUnderstanding(add_custom, AddCustomOp::InferShape);
REGISTER_OP_CHECK(add_custom, AddCustomOp::InferDataType, AddCustomTilingFunc, AddCustomCheck);