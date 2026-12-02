/**
 * @file    add_custom.h
 * @brief   add_custom 算子 Host 侧接口声明。
 *
 * 声明 AddCustomImpl（继承 ge::Operator），实现 InferShape / InferDataType / Tiling，
 * 供 CANN GE 框架在构图与调度阶段调用。
 */
#ifndef ADD_CUSTOM_HOST_H
#define ADD_CUSTOM_HOST_H

#include <vector>

#include "operator.h"
#include "register.h"
#include "tensor.h"
#include "tiling/platform.h"

#include "add_custom_tiling.h"

namespace ge {

/**
 * @brief add_custom 算子的 Host 侧实现。
 *
 * 算子：z = x + y，x/y/z 均为 float16、二维 [N2, N1]、数据格式 ND。
 */
class AddCustomImpl : public ge::Operator {
 public:
    /// 推断输出 z 的形状（与输入 x 相同，逐元素加法不广播）。
    Status InferShape(const NetInputList &inputs, NetOutputList &outputs) override;

    /// 推断输出 z 的数据类型（float16）。
    Status InferDataType(const NetInputList &inputs, NetOutputList &outputs) override;

    /// 计算分块参数并填充 AddCustomTiling（供 Kernel 使用）。
    Status Tiling(const TilingData &tiling, TilingData &tilingData,
                  const std::vector<Tensor> &inputTensors,
                  const std::vector<Tensor> &outputTensors,
                  const TilingContext &context) override;
};

}  // namespace ge

#endif  // ADD_CUSTOM_HOST_H
