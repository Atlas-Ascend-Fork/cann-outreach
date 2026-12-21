#include "acl/acl.h"
#include "ascendc.h"
#include "register/op_impl.h"

using namespace AscendC;

// Kernel 入口函数，执行逐元素加法 z = x + y
// x, y, z 均为 2D 张量，shape 为 [N2, N1]，数据类型为 float16，格式为 ND
template <typename T>
__aicore__ __kernel__ void add_custom_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z, int32_t totalLen) {
    // 计算单个 Core 处理的数据范围
    int32_t coreIdx = GetBlockIdx();
    int32_t coreNum = GetCoreNum();
    
    // 按 Core 数均分数据
    int32_t perCoreLen = totalLen / coreNum;
    int32_t remainder = totalLen % coreNum;
    
    int32_t curStart = coreIdx * perCoreLen + (coreIdx < remainder ? coreIdx : remainder);
    int32_t curLen = perCoreLen + (coreIdx < remainder ? 1 : 0);
    
    if (curLen <= 0) {
        return;
    }
    
    // 分配 Local 内存
    LocalTensor<T> xLocal = LocalTensor<T>::template AllocTensor<T>(curLen);
    LocalTensor<T> yLocal = LocalTensor<T>::template AllocTensor<T>(curLen);
    LocalTensor<T> zLocal = LocalTensor<T>::template AllocTensor<T>(curLen);
    
    // 从 GM 搬移到 Local
    DataCopy(xLocal, x + curStart * sizeof(T), curLen * sizeof(T));
    DataCopy(yLocal, y + curStart * sizeof(T), curLen * sizeof(T));
    
    // 执行逐元素加法 z = x + y
    T *xPtr = xLocal.Get<T>();
    T *yPtr = yLocal.Get<T>();
    T *zPtr = zLocal.Get<T>();
    
    for (int32_t i = 0; i < curLen; ++i) {
        zPtr[i] = xPtr[i] + yPtr[i];
    }
    
    // 搬移结果回 GM
    DataCopy(z + curStart * sizeof(T), zLocal, curLen * sizeof(T));
    
    // 释放 Local 内存
    LocalTensor<T>::template FreeTensor<T>(xLocal);
    LocalTensor<T>::template FreeTensor<T>(yLocal);
    LocalTensor<T>::template FreeTensor<T>(zLocal);
}

// 算子注册
ASCENDC_KERNEL_CLASS(add_custom, add_custom_kernel<float16>)