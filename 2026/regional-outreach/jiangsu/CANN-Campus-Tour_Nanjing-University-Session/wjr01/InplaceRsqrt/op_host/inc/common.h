/**
 * @file common.h
 * @brief InplaceRsqrt 公共常量。
 *
 * 算子名 / kernel 入口名需在三处保持一致：
 *   1) 图算子注册（op_graph/inplace_rsqrt.cc）
 *   2) Kernel 入口函数（op_kernel/src/inplace_rsqrt_kernel.cpp 的 extern "C" 函数）
 *   3) Tiling 绑定
 */
#ifndef INPLACE_RSQRT_COMMON_H
#define INPLACE_RSQRT_COMMON_H

/// 算子名（注册名）
constexpr char OP_NAME[] = "InplaceRsqrt";

/// Kernel 入口函数名（extern "C" 导出，供框架按名调用）
constexpr char KERNEL_ENTRY[] = "inplace_rsqrt";

#endif  // INPLACE_RSQRT_COMMON_H
