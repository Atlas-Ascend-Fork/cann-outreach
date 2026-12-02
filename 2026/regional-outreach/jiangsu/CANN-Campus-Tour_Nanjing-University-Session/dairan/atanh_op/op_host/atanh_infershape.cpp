/**
 * @file atanh_infershape.cpp
 * @brief atanh 算子 Shape 推断实现
 *
 * atanh 为逐元素算子，输出 shape 与输入 shape 完全一致：
 * 输入为 4 维 ND 形状 [N4, N3, N2, N1]，输出同形状。
 */
#include "atanh.h"

#include "common/common.h"
#include "op_def/proto/op_def.pb.h"

namespace ops {

Status AtanhInferShape(const OpDefBuilder &opDefBuilder, std::vector<TensorShape> &outputShapes,
                       const std::vector<TensorShape> &inputShapes, const OpDefContext &opDefContext)
{
    // 输出 shape 与第一个输入 shape 一致
    outputShapes[0] = inputShapes[0];
    return Status::OK;
}

}  // namespace ops
