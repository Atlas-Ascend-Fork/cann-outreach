/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the MIT License.
 *
 * atanh_tiling.h
 *
 * 定义 Host 侧（tiling 计算）与 Kernel 侧（核函数计算）共享的 TilingData
 * 结构体。Host 侧在 Init 中填充该结构体并序列化，Kernel 侧将其反序列化后
 * 读取，以决定每个 AICore 需要处理的元素范围与块（block）划分方式。
 */
#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include <cstdint>

namespace atanh {

/*
 * atanh 算子的 tiling 数据结构。
 *
 * 约定：
 *   - 输入/输出均为 4 维 float16 张量，形状一致，如 [N4, N3, N2, N1]；
 *   - 元素总数 totalElements = N4 * N3 * N2 * N1，按 AICore 数量切分；
 *   - 每个 AICore 再按 blockDim（一次 UB 迭代处理的元素上限）切分为若干块。
 *
 * 字段说明：
 *   coreCount       : 设备上可用的 AICore 总数；
 *   perCoreCount    : 前 (coreCount-1) 个 AICore 各自负责的元素数（整除部分）；
 *   lastCoreCount   : 最后一个 AICore 负责的元素数（包含不能整除的余数）；
 *   blockDim        : 每个 block 最多处理的元素数（受 UB 容量限制）；
 *   blockNumPerCore : 前 (coreCount-1) 个 AICore 各自需要处理的 block 数；
 *   lastBlockLen    : 单个 AICore 内最后一个 block 的元素数（可能小于 blockDim）。
 */
struct TilingData {
    uint32_t coreCount;
    uint64_t perCoreCount;
    uint64_t lastCoreCount;
    uint64_t blockDim;
    uint64_t blockNumPerCore;
    uint64_t lastBlockLen;
};

} // namespace atanh

#endif // ATANH_TILING_H
