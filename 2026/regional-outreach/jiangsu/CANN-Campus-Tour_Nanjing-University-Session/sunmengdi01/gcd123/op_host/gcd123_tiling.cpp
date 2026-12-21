#include "gcd123_op_host.h"
#include <algorithm>

// GCD123 Tiling 实现
class Gcd123Tiling {
public:
    // 计算 Tiling 参数
    static int CalculateTiling(const int64_t* selfShape, 
                              const int64_t* otherShape,
                              const int64_t* outShape,
                              TilingData* tilingData) {
        // 计算总元素数量
        int64_t totalElements = 1;
        for (int i = 0; i < 4; ++i) {
            totalElements *= outShape[i];
        }
        
        // 根据核心数量设置分块策略
        int64_t coreNum = 20;  // Ascend 910 默认核心数
        int64_t baseFactor = (totalElements + coreNum - 1) / coreNum;
        
        tilingData->block_factor = baseFactor;
        tilingData->base_factor = baseFactor;
        tilingData->repeat_times = (totalElements + baseFactor - 1) / baseFactor;
        tilingData->core_num = coreNum;
        
        return 0;
    }
};