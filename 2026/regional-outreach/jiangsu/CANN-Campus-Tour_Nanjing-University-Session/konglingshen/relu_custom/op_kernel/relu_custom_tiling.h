/*!
 * \file relu_custom_tiling.h
 * \brief ReluCustom 算子 TilingData 结构定义（标准 C++ 语法定义方式）
 *
 * 该头文件放在 op_kernel 目录下，由 host 侧 tiling 函数与 kernel 侧入口共同包含：
 *  - host 侧通过 context->GetTilingData<TilingData>() 获取并赋值；
 *  - kernel 侧通过 REGISTER_TILING_DEFAULT(TilingData) + GET_TILING_DATA 解析。
 */
#ifndef RELU_CUSTOM_TILING_H
#define RELU_CUSTOM_TILING_H

#include <cstdint>

class TilingData {
public:
    uint32_t totalLength = 0; // 输入张量总元素个数（4 维 shape [N4,N3,N2,N1] 各维乘积）
    uint32_t blockLength = 0; // 每个 AI Core 处理的数据长度（向上取整，末核处理尾数）
    uint32_t tileLength  = 0; // 单核内每个 tile 的元素个数
};

#endif // RELU_CUSTOM_TILING_H
