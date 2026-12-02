#ifndef RELU_TILING_H
#define RELU_TILING_H

#include <cstdint>

// ============================================================================
// Relu Tiling 数据结构（标准 C++ 语法定义）
//
// 约束说明（CANN 标准 C++ 语法 TilingData 规范）：
// 1. 本头文件必须放在 op_kernel 目录下（算子源码发布时仅打包该目录文件）；
// 2. 成员变量不支持指针、引用类型，仅支持 POD 类型，不支持继承/模板；
// 3. 结构体获取后不包含初值，host 侧必须显式为每个成员赋值。
// ============================================================================
class ReluTilingData {
public:
    uint32_t totalLength;  // 待计算数据总元素数（输入 4 维 shape 各维之积）
    uint32_t tileNum;      // 每个 AI Core 上数据切分的分块数
};

#endif  // RELU_TILING_H
