/**
 * @file add_custom.cpp
 * @brief add_custom 算子的 Host 侧实现
 *
 * 包含 InferShape 形状推断函数、Tiling 分块计算函数以及算子注册入口。
 * add_custom 对两个 2 维输入张量 x、y 执行逐元素加法 z = x + y，
 * 数据类型为 float16，数据格式为 ND。
 */
#include <string>
#include <vector>

#include "acl/acl.h"
#include "register/op_kernel.h"
#include "add_custom_tiling.h"

using namespace optiling;
using namespace ge;

/**
 * @brief add_custom 算子的形状推断函数
 *
 * 输入 x、y 形状均为 [N2, N1]，输出 z 与输入形状相同。
 * 要求 x 与 y 形状一致。
 *
 * @param context 形状推断上下文
 * @return GRAPH_SUCCESS 成功，其它值表示失败
 */
static ge::graphStatus InferShapeAddCustom(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);

    // 检查输入是否有效
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 检查输入维度是否为 2 维
    if (xShape->GetDimNum() != 2 || yShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    // 检查 x 和 y 形状是否一致
    if (xShape->GetDim(0) != yShape->GetDim(0) ||
        xShape->GetDim(1) != yShape->GetDim(1)) {
        return ge::GRAPH_FAILED;
    }

    // 输出 z 与输入形状相同
    gert::Shape *outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *xShape;

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 注册 InferShape 函数
 */
REGIST_INFER_SHAPE_FUNC(AddCustom, InferShapeAddCustom);

/**
 * @brief add_custom 算子的 Tiling 分块计算函数
 *
 * 计算总元素数，填充 AddCustomTilingData 供 Kernel 侧使用。
 * 对于逐元素加法，将全部数据作为一个分块处理（由 Kernel 侧
 * 根据 UB 容量在内部进行循环分块）。
 *
 * @param context Tiling 上下文
 * @return GRAPH_SUCCESS 成功，其它值表示失败
 */
static ge::graphStatus TilingAddCustom(gert::TilingContext *context)
{
    // 获取输入形状
    const gert::Shape *xShape = context->GetInputShape(0)->GetOutputStorage()
                                      ->GetTensorDesc()
                                      ->GetShape();
    // 更常见的写法：
    // const gert::Shape *xShape = context->GetInputDesc(0)->GetShape();
    // 此处使用更标准的 API：
    auto xTensorDesc = context->GetInputDesc(0);
    auto yTensorDesc = context->GetInputDesc(1);
    if (xTensorDesc == nullptr || yTensorDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const ge::Shape &xDescShape = xTensorDesc->GetShape();
    if (xDescShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    // 计算总元素数
    uint64_t totalRow = static_cast<uint64_t>(xDescShape.GetDim(0));
    uint64_t totalCol = static_cast<uint64_t>(xDescShape.GetDim(1));
    uint64_t totalElements = totalRow * totalCol;

    // 检查是否溢出
    if (totalElements > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }

    // 获取或创建 TilingData 缓冲区
    size_t tilingDataSize = sizeof(AddCustomTilingData);
    void *tilingDataBuf = context->GetTilingData(tilingDataSize);
    if (tilingDataBuf == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 填充 Tiling 数据
    AddCustomTilingData *tilingData =
        static_cast<AddCustomTilingData *>(tilingDataBuf);
    tilingData->totalRow = static_cast<uint32_t>(totalRow);
    tilingData->totalCol = static_cast<uint32_t>(totalCol);

    // 设置核数（对于简单逐元素加法，使用默认核数即可）
    // 实际项目中可通过 platform_ascendc 获取 SoC 信息来动态设置
    context->SetBlockDim(8);

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 注册 Tiling 函数
 */
REGIST_TILING_FUNC(AddCustom, TilingAddCustom);

/**
 * @brief 算子注册入口
 *
 * 将算子的 InferShape 函数、Tiling 函数注册到算子编译框架。
 */
REGIST_OP_INFO(AddCustom);