/**
 * @file atanh.h
 * @brief atanh 算子公共头文件（Host / Kernel 共用）
 *
 * 定义 Tiling 数据结构 TilingData、Kernel 侧 Tiling 参数获取结构体
 * TilingGet，以及 Host 侧 InferShape / Tiling 函数声明。
 */
#ifndef ATANH_H
#define ATANH_H

#include <cstdint>
#include <vector>

#include "kernel_operator.h"
#include "register/ops.h"
#include "tiling_api.h"

namespace optiling {

/**
 * @brief 算子 Tiling 参数结构体（Host 计算，Kernel 使用）
 */
struct TilingData {
    uint32_t coreNum;     // AICore 数量
    uint32_t blockNum;    // 每核连续处理的 block 数量
    uint32_t totalSize;   // 输入元素总数（float16 元素个数）
    uint32_t blockSize;   // 单个 block 的元素个数
};

/**
 * @brief Kernel 侧 Tiling 参数获取结构体
 *
 * 作为算子 Kernel 入口函数的最后一个参数，由框架自动填充 tilingData。
 */
struct TilingGet : public TilingBase {
    TilingData tilingData;
};

}  // namespace optiling

namespace ops {

/**
 * @brief atanh 算子 Shape 推断：输出 shape 与输入一致（逐元素算子）
 */
Status AtanhInferShape(const OpDefBuilder &opDefBuilder, std::vector<TensorShape> &outputShapes,
                       const std::vector<TensorShape> &inputShapes, const OpDefContext &opDefContext);

/**
 * @brief atanh 算子 Tiling 计算
 */
Status AtanhTiling(const TilingContext *context);

}  // namespace ops

#endif  // ATANH_H
