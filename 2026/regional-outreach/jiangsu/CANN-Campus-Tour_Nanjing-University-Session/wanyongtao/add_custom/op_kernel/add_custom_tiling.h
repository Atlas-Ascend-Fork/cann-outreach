#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include <cstdint>

// add_custom 算子 TilingData 定义（Host 侧与 Kernel 侧共享）。
// 使用标准 C++ 语法定义：字段为固定大小、可直接复制的简单类型，
// 不含指针、引用与成员函数。
struct AddCustomTilingData {
    uint32_t totalLength;     // 总计算数据量（N2 * N1）
    uint32_t perBlockLength;  // 每个 Block 处理的元素数（向上取整）
    uint32_t tileNum;         // 每个 Block 内部的分块数量
    uint32_t tileLength;      // 单次搬运/计算的 tile 长度（按 16 元素、即 32 字节向上对齐）
};

#endif // ADD_CUSTOM_TILING_H
