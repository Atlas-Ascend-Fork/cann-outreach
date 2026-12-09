/**
 * @file atanh_tiling.h
 * @brief atanh 算子 TilingData 结构体定义（Host 侧与 Kernel 侧共享）
 *
 * 采用标准 C++ 结构体定义方式（CANN 工程化算子开发流程）：
 *  - Host 侧通过 context->GetTilingData<AtanhTilingData>() 获取并赋值；
 *  - Kernel 侧通过 REGISTER_TILING_DEFAULT / GET_TILING_DATA 宏反序列化使用。
 */
#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include <cstdint>

/**
 * @brief atanh 算子 Tiling 参数结构体
 *
 * 多核切分与尾块处理策略：
 *  - 每个核处理 blockLength 个元素，最后一个核额外处理 lastCoreExtraLen 个元素（余数）；
 *  - 每个核的数据长度均为 16 元素（32B）对齐，满足 MTE 搬运对齐要求；
 *  - 核内再按 tileLength 元素切分为主块，末块为尾块（长度 coreLen % tileLength，
 *    16 元素对齐，为 0 时无尾块），Kernel 侧自行计算。
 */
struct AtanhTilingData {
    uint32_t coreNum;          ///< 启动的核数
    uint32_t blockLength;      ///< 每个核计算的数据长度（元素个数，16 元素对齐）
    uint32_t lastCoreExtraLen; ///< 最后一个核额外处理的数据长度（元素个数，16 元素对齐）
    uint32_t tileLength;       ///< 每个主块的数据长度（元素个数，16 元素对齐）
    uint32_t tmpBufferSize;    ///< Kernel 侧 Atanh 接口所需临时空间大小（字节）
};

#endif // ATANH_TILING_H
