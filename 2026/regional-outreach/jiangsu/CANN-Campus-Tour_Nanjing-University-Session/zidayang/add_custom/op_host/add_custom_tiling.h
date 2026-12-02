/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 tiling 数据结构（host / device 共用）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t TilingError;
#define TILING_SUCCESS 0
#define TILING_ERROR   (-1)

/**
 * @brief add_custom 算子 tiling 数据
 *
 * 算子为逐元素加法，kernel 侧自行完成多核切分与核内切块，
 * host 侧只需提供数据总长度（元素个数 N2 * N1）。
 */
struct AddCustomTilingData {
    uint32_t totalLength; // 数据总元素个数 N2 * N1
};

/**
 * @brief host 侧 tiling 函数
 *
 * @param shapeN2   张量第 0 维长度 N2
 * @param shapeN1   张量第 1 维长度 N1
 * @param tiling    tiling 数据缓冲区（由框架分配）
 * @param blockDim  AI Core 数量（kernel 内通过 GetBlockNum() 获取，此处仅用于校验）
 * @param tilingSize tiling 数据总大小（字节，输出）
 * @return TILING_SUCCESS 成功；TILING_ERROR 失败
 */
TilingError AddCustomTiling(
    const uint32_t& shapeN2, const uint32_t& shapeN1,
    uint32_t* tiling, const uint32_t& blockDim, uint32_t& tilingSize);

#ifdef __cplusplus
}
#endif

#endif // ADD_CUSTOM_TILING_H
