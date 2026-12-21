#include "relu.h"
#include "register/op_kernel_register.h"
#include "acl/acl_base.h"

using namespace AscendC;

namespace opbuild {

// Tiling 函数实现
void ReluTiling(const TensorDesc& xDesc, TensorDesc& yDesc, TilingData& tilingData)
{
    // 获取输入形状
    auto inputShape = xDesc.GetShape();
    int32_t inputDims = inputShape.size();
    
    // 设置输出形状（与输入相同）
    yDesc.SetShape(inputShape);
    yDesc.SetDataType(xDesc.GetDataType());
    yDesc.SetFormat(xDesc.GetFormat());
    
    // 计算 tiling 参数
    uint64_t totalSize = 1;
    for (int32_t i = 0; i < inputDims; i++) {
        totalSize *= inputShape[i];
    }
    
    // 设置 block 参数
    tilingData.SetBlockSize(1024);  // 每个 block 处理的元素数量
    tilingData.SetBlockNum((totalSize + tilingData.GetBlockSize() - 1) / tilingData.GetBlockSize());
}

} // namespace opbuild