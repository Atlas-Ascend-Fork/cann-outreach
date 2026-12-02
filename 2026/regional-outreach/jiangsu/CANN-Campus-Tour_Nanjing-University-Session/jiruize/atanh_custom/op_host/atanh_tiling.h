/**
 * @file atanh_tiling.h
 * @brief atanh 自定义算子 TilingData 定义（Host 侧与 Kernel 侧共享）
 *
 * Host 侧 Tiling 函数将分块参数写入该结构体，
 * Kernel 侧通过该结构体读取分块参数完成数据切分计算。
 */

#ifndef ATANH_CUSTOM_TILING_H
#define ATANH_CUSTOM_TILING_H

#include <cstdint>

/**
 * @struct AtanhTilingData
 * @brief atanh 算子 tiling 参数
 */
struct AtanhTilingData {
    uint32_t totalElements;  // 输入张量元素总数（N4 * N3 * N2 * N1）
    uint32_t blockNum;       // 启动的 AICore 核数
    uint32_t numPerCore;     // 每个核处理的元素数（除最后一个核外）
    uint32_t tailNum;        // 最后一个核处理的元素数
    uint32_t tmpBufferSize;  // Atanh 计算所需每核临时空间大小（字节）
};

#endif  // ATANH_CUSTOM_TILING_H
