/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子 Tiling 参数定义与计算接口
 *
 * 算子定义: z = x + y (逐元素加法)
 *   x, y, z: 2 维 float16 张量, ND 格式, shape [N2, N1]
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * @brief add_custom 算子 Tiling 参数结构
 *
 * Host 侧根据输入张量形状与 AI Core 数量计算 tiling 参数,
 * 写入 tiling buffer; Kernel 侧通过 GM 指针读取并据此划分数据并行。
 */
typedef struct {
    uint32_t coreNum;         /**< 参与计算的 AI Core 总数 */
    uint32_t blockDim;        /**< 单块元素个数 (float16) */
    uint32_t blockNum;        /**< 整个张量切分的总块数 */
    uint32_t blockNumPerCore; /**< 单个 AI Core 最多处理的块数 (向上取整) */
    uint32_t totalElem;       /**< 张量总元素个数 (N2 * N1) */
} TilingAddCustom;

/**
 * @brief add_custom 算子 Tiling 参数计算接口 (Host 侧)
 *
 * 对齐约束: 逐元素拷贝要求数据长度为 32 字节的整数倍,
 * float16 下即要求 totalElem 为 16 的整数倍, 不满足时返回 false。
 *
 * @param[in]  totalElem 输入张量总元素个数 (N2 * N1)
 * @param[in]  coreNum   参与的 AI Core 总数
 * @param[out] tiling    Tiling 参数结构输出指针
 * @return  true 计算成功; false 入参非法
 */
bool TilingAddCustom(uint32_t totalElem, uint32_t coreNum, TilingAddCustom *tiling);

#endif // ADD_CUSTOM_TILING_H
