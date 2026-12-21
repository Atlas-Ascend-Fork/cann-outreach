#include "register/tiling.h"
#include "acl/acl.h"

using namespace AscendC;

// Tiling 函数：计算每个 Core 的处理范围和内存布局
// x, y, z 均为 2D 张量，shape 为 [N2, N1]，数据类型为 float16，格式为 ND
TILING_FUNC(add_custom_tiling) {
    // 获取输入张量信息
    TilingInfo tiling;
    
    // 输入张量 x 的 shape
    const TensorDesc& xDesc = tiling.GetInputDesc(0);
    const TensorDesc& yDesc = tiling.GetInputDesc(1);
    const TensorDesc& zDesc = tiling.GetOutputDesc(0);
    
    // 验证形状一致性
    int64_t xN2 = xDesc.GetShape()[0];
    int64_t xN1 = xDesc.GetShape()[1];
    int64_t yN2 = yDesc.GetShape()[0];
    int64_t yN1 = yDesc.GetShape()[1];
    int64_t zN2 = zDesc.GetShape()[0];
    int64_t zN1 = zDesc.GetShape()[1];
    
    // 检查 y 和 z 的形状是否与 x 一致（广播或相同形状）
    if (yN2 != xN2 || yN1 != xN1) {
        tiling.SetStatus(TILING_ERROR_INVALID_SHAPE);
        return;
    }
    
    // 设置输出形状
    tiling.GetOutputDesc(0).SetShape({xN2, xN1});
    
    // 计算总元素数
    int64_t totalLen = xN2 * xN1;
    
    // 存储 tiling 信息到 GM
    TilingData* tilingData = (TilingData*)tiling.GetTilingDataGM();
    tilingData->totalLen = (int32_t)totalLen;
    
    tiling.SetStatus(TILING_OK);
}