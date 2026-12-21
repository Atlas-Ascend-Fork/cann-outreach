#ifndef RELU_H
#define RELU_H

#include "acl/acl_base.h"
#include "register/op_kernel.h"

namespace opbuild {

// Relu 算子类定义
class ReluOp {
public:
    ReluOp() = default;
    ~ReluOp() = default;

    // 算子推理函数
    int Infer(const TensorDesc& xDesc, TensorDesc& yDesc);
    
    // Tiling 函数
    void Tiling(const TensorDesc& xDesc, TensorDesc& yDesc, TilingData& tilingData);
};

} // namespace opbuild

#endif // RELU_H