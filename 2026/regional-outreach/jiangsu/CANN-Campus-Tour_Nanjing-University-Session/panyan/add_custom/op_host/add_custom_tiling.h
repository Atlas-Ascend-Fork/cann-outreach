/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * add_custom 算子 Tiling 参数定义(Host / Kernel 共享头文件)
 *
 * 该文件同时被 op_host/add_custom.cpp 与 op_kernel/add_custom.cpp 包含:
 *   - Host 侧: 用 BEGIN_TILING_DATA_DEF 定义结构体并序列化保存到 tiling buffer;
 *   - Kernel 侧: 用 GET_TILING_DATA 反序列化读取。
 *
 * 切分模型(支持任意 totalLength, 见 README「Tiling 与并行切分」):
 *   核间   : totalLength 先按 datablock(32B / 16 个 half)向上对齐, 再尽量均分到
 *            BLOCK_DIM 个核; 不能整除时前 formerNum 个核各多分一个 datablock。
 *            Host 侧逐核算好 offset / blockLength / tileNum / lastTileLength,
 *            Kernel 侧按 GetBlockIdx() 直接索引, 无需重复计算。
 *   核内   : 每核数据切 tileNum 个主块(每块 tileLength 个元素), 剩余不足一个主块的
 *            部分为尾块 lastTileLength(datablock 对齐, 冗余元素参与 elewise 计算)。
 *   元素布局: ND 2 维 [N2, N1] 在内存中连续存放, 等价于 totalLength 个元素的
 *            一维向量, 故按总元素数切分, 无需单独处理行列。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// AddCustomTilingData: add_custom 算子的 Tiling 参数
//   核间 / 核内切分参数全部由 Host 侧 TilingFunc 计算并序列化, Kernel 侧只读取。
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    // 输入总元素个数(未对齐), 2 维 [N2, N1] -> N2 * N1
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    // 使用 BLOCK_DIM 个 AI Core 做核间并行
    TILING_DATA_FIELD_DEF(uint32_t, blockDim);
    // 一个 datablock 包含的元素个数(32B / sizeof(half) = 16)
    TILING_DATA_FIELD_DEF(uint32_t, alignNum);
    // 主块长度(datablock 对齐), 所有核相同
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);
    // 每核切分参数(按核序号索引, 共 blockDim 项):
    //   offsets[i]      : 核 i 在全局数据中的起始偏移(元素个数)
    //   blockLengths[i] : 核 i 处理的数据量(datablock 对齐)
    //   tileNums[i]     : 核 i 的主块个数
    //   lastTileLengths[i]: 核 i 的尾块长度(datablock 对齐), 0 表示无尾块
    TILING_DATA_FIELD_DEF_ARR(uint32_t, MAX_BLOCK_NUM, offsets);
    TILING_DATA_FIELD_DEF_ARR(uint32_t, MAX_BLOCK_NUM, blockLengths);
    TILING_DATA_FIELD_DEF_ARR(uint32_t, MAX_BLOCK_NUM, tileNums);
    TILING_DATA_FIELD_DEF_ARR(uint32_t, MAX_BLOCK_NUM, lastTileLengths);
END_TILING_DATA_DEF;

// 将 TilingData 结构体注册到 AddCustom 算子(Kernel 侧 GET_TILING_DATA 依赖此注册)
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H