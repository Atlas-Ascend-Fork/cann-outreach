/**
 * add_custom 算子 Host 侧实现
 * 
 * 功能：算子注册、形状推导、数据类型推导、Tiling 计算
 */

#include "add_custom_tiling.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
using namespace registering;

namespace optiling {

// 算子注册结构
struct AddCustomOprt {
    static ge::graphStatus InferShape(gert::InferShapeContext *context) const;
    static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) const;
    static ge::graphStatus TilingFunc(gert::TilingContext *context);
};

// 形状推导：输入输出形状相同
ge::graphStatus AddCustomOprt::InferShape(gert::InferShapeContext *context) const
{
    // 获取输入形状
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);

    // 验证输入形状
    if (xShape == nullptr || yShape == nullptr) {
        OP_LOGE(context->GetOpName(), "Input shape is null");
        return ge::GRAPH_FAILED;
    }

    // 验证维度：必须是 2 维
    if (xShape->GetDimNum() != 2 || yShape->GetDimNum() != 2) {
        OP_LOGE(context->GetOpName(), "Input shape must be 2D");
        return ge::GRAPH_FAILED;
    }

    // 验证形状一致
    if (xShape->GetDim(0) != yShape->GetDim(0) || 
        xShape->GetDim(1) != yShape->GetDim(1)) {
        OP_LOGE(context->GetOpName(), "Input shapes do not match");
        return ge::GRAPH_FAILED;
    }

    // 设置输出形状
    gert::Shape *outputShape = context->GetOutputShape(0);
    *outputShape = *xShape;

    return ge::GRAPH_SUCCESS;
}

// 数据类型推导：输出类型与输入相同
ge::graphStatus AddCustomOprt::InferDataType(gert::InferDataTypeContext *context) const
{
    // 获取输入数据类型
    ge::DataType xType = context->GetInputDataType(0);
    ge::DataType yType = context->GetInputDataType(1);

    // 验证数据类型一致
    if (xType != yType) {
        OP_LOGE(context->GetOpName(), "Input data types do not match");
        return ge::GRAPH_FAILED;
    }

    // 验证数据类型为 float16
    if (xType != ge::DT_FLOAT16) {
        OP_LOGE(context->GetOpName(), "Input data type must be float16");
        return ge::GRAPH_FAILED;
    }

    // 设置输出数据类型
    context->SetOutputDataType(0, xType);

    return ge::GRAPH_SUCCESS;
}

// Tiling 函数：计算分块参数
ge::graphStatus AddCustomOprt::TilingFunc(gert::TilingContext *context)
{
    // 获取输入形状
    const gert::Shape *xShape = context->GetInputShape(0);
    uint32_t n2 = xShape->GetDim(0);
    uint32_t n1 = xShape->GetDim(1);
    uint32_t totalLength = n2 * n1;

    // 计算 tile 参数
    uint32_t tileLength = ADD_CUSTOM_TILE_LENGTH;
    uint32_t tileNum = (totalLength + tileLength - 1) / tileLength;

    // 限制 tile 数量
    if (tileNum > ADD_CUSTOM_MAX_TILE_NUM) {
        tileNum = ADD_CUSTOM_MAX_TILE_NUM;
    }

    // 设置 tiling 数据
    AddCustomTilingData *tiling = 
        context->GetRawTilingData()->GetData<AddCustomTilingData>();
    
    tiling->totalLength = totalLength;
    tiling->tileNum = tileNum;
    tiling->n1 = n1;
    tiling->n2 = n2;

    // 设置 block 维度
    context->SetBlockDim(12);  // 使用 12 个 AI Core

    return ge::GRAPH_SUCCESS;
}

// 注册算子实现
IMPL_OP(add_custom)
    .InferShape(AddCustomOprt::InferShape)
    .InferDataType(AddCustomOprt::InferDataType)
    .Tiling(AddCustomOprt::TilingFunc);

}  // namespace optiling