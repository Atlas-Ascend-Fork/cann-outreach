#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

constexpr uint32_t USE_CORE_NUM = 8;  // 使用的AI Core数量，kernel与host侧保持一致

struct AddCustomTilingData {
    uint32_t totalLength;  // 张量元素总个数 N1 * N2
    uint32_t blockLength;  // 均分时每个AI Core处理的元素个数
    uint32_t tileNum;      // 每个AI Core内部分块循环次数
};

#endif  // ADD_CUSTOM_TILING_H
