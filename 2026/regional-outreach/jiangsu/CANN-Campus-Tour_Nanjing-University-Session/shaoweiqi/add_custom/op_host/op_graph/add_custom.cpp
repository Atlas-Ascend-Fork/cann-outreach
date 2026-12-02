/**
 * @file add_custom.cpp
 * @brief add_custom 算子图侧解析器 (op_graph)
 *
 * 提供 shape 推断与数据类型推断函数, 函数名与
 * op_host/op_def/add_custom.tde 中 OpDynamicInfo 的
 * InferShape / InferDataType 配置一致。
 *
 * add_custom: z = x + y (逐元素加法), 输出 shape 与输入 x 相同。
 */

#include <vector>

#include "graph/tensor_desc.h"

namespace ge {

/**
 * @brief shape 推断
 *
 * 逐元素加法, 输出 z 的 shape 与输入 x 完全一致 (广播约束由算子定义保证 x/y 同 shape)。
 *
 * @param[in]  xDesc     输入张量 x 的描述
 * @param[in]  yDesc     输入张量 y 的描述
 * @param[out] outDescs  输出张量描述列表
 * @retval true  推断成功
 * @retval false 推断失败
 */
bool AddCustomInferShape(const ge::graph::TensorDesc &xDesc,
                         const ge::graph::TensorDesc &yDesc,
                         std::vector<ge::graph::TensorDesc> &outDescs) {
  (void)yDesc;
  if (outDescs.size() != 1) {
    return false;
  }
  // 输出 shape = 输入 x 的 shape
  outDescs[0].SetShape(xDesc.GetShape());
  return true;
}

/**
 * @brief 数据类型推断
 *
 * 输出 z 的数据类型与输入 x 相同 (float16)。
 *
 * @param[in]  xDesc     输入张量 x 的描述
 * @param[in]  yDesc     输入张量 y 的描述
 * @param[out] outDescs  输出张量描述列表
 * @retval true  推断成功
 * @retval false 推断失败
 */
bool AddCustomInferDataType(const ge::graph::TensorDesc &xDesc,
                            const ge::graph::TensorDesc &yDesc,
                            std::vector<ge::graph::TensorDesc> &outDescs) {
  (void)yDesc;
  if (outDescs.size() != 1) {
    return false;
  }
  // 输出数据类型 = 输入 x 的数据类型
  outDescs[0].SetDataType(xDesc.GetDataType());
  return true;
}

}  // namespace ge
