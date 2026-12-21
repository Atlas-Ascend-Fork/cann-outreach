#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// Tiling 常量配置
constexpr uint32_t UB_BLOCK_SIZE = 32 * 1024;       // UB 单次最大处理元素数（half 元素）
constexpr uint32_t TILE_BLOCK_FACTOR = 1;            // Tile 分块因子
constexpr uint32_t MAX_REPEAT_PER_CORE = 128;        // 单核最大循环次数

// Tiling 数据结构
struct AddCustomTilingInfo {
    uint64_t N2;              // 输入张量行数
    uint64_t N1;              // 输入张量列数
    uint32_t singleCoreSize;  // 单核每次处理元素数
    uint32_t totalRepeatTime; // 总循环次数
    uint32_t realInputSize;   // 实际每次处理元素数
    uint32_t coreNum;         // 使用核数
    uint32_t reserved[3];     // 对齐保留
};

#endif // ADD_CUSTOM_TILING_H