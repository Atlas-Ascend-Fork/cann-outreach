/**
 * @file gcd123_tiling.cpp
 * @brief gcd123 算子 tiling 数据生成（Host 侧）。
 *
 * 读取两个输入张量的形状，校验 4 维与可广播性，计算广播后的输出形状，
 * 填充 gcd123::Gcd123TilingData 并写回 TilingContext；最后通过
 * REGISTER_TILING_FUNCTOR 将该 tiling 函数注册到 CANN 框架。
 */
#include "gcd123_tiling.h"

#include "register/op_def.h"
#include "register/op_def_util.h"
#include "register/tensor.h"
#include "tiling/platform.h"

namespace ge {

/**
 * @brief 生成 tiling 数据。
 *
 * @param context CANN 传入的 tiling 上下文
 * @return STATUS_SUCCESS 成功；STATUS_FAILED 形状非法或不可广播
 */
ge::graph::Status Gcd123GenerateTiling(ge::graph::TilingContext *context)
{
    if (context == nullptr) {
        return ge::graph::STATUS_FAILED;
    }

    const std::vector<int64_t> &selfShape = context->GetInputShape(0);
    const std::vector<int64_t> &otherShape = context->GetInputShape(1);

    // 仅支持 4 维 [N4, N3, N2, N1]
    if (selfShape.size() != 4 || otherShape.size() != 4) {
        return ge::graph::STATUS_FAILED;
    }

    // 计算广播后的输出形状
    std::vector<int64_t> outShape;
    if (!gcd123::BroadcastShape4D(selfShape, otherShape, outShape)) {
        return ge::graph::STATUS_FAILED;
    }

    gcd123::Gcd123TilingData data;
    data.outShape = gcd123::Gcd123Shape4D(static_cast<uint32_t>(outShape[0]),
                                          static_cast<uint32_t>(outShape[1]),
                                          static_cast<uint32_t>(outShape[2]),
                                          static_cast<uint32_t>(outShape[3]));
    data.selfShape = gcd123::Gcd123Shape4D(static_cast<uint32_t>(selfShape[0]),
                                           static_cast<uint32_t>(selfShape[1]),
                                           static_cast<uint32_t>(selfShape[2]),
                                           static_cast<uint32_t>(selfShape[3]));
    data.otherShape = gcd123::Gcd123Shape4D(static_cast<uint32_t>(otherShape[0]),
                                            static_cast<uint32_t>(otherShape[1]),
                                            static_cast<uint32_t>(otherShape[2]),
                                            static_cast<uint32_t>(otherShape[3]));
    data.outTotalCount = data.outShape.Count();

    // 默认单 AI Core 处理全部元素；实际部署时可根据芯片 AI Core 数量
    // 通过 AscendISAOpsConfig / 配置接口调整（Kernel 侧按 coreCount 切分）。
    data.coreCount = 1;

    context->SetTilingData(&data, sizeof(gcd123::Gcd123TilingData));
    return ge::graph::STATUS_SUCCESS;
}

}  // namespace ge

// 注册 tiling 生成函数：AI Core 类型为 AscendC，算子注册名为 Gcd123
REGISTER_TILING_FUNCTOR("AscendC", "Gcd123", ge::Gcd123GenerateTiling)
