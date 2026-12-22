/*!
 * \file gelu_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _GELU_TILING_DATA_H_
#define _GELU_TILING_DATA_H_

// host 与 kernel 共用的分块常量
constexpr int64_t GELU_ALIGN_NUM = 256;     // 分块大小按该元素数对齐，保证搬运 32B 对齐
constexpr int64_t GELU_UB_RESERVED = 32768; // UB 预留空间（字节），覆盖 Tanh 临时空间与系统占用
constexpr int64_t GELU_UB_BYTES_FP32 = 24;  // fp32 路径单元素 UB 占用：输入/输出双缓冲 + 2 个 fp32 临时
constexpr int64_t GELU_UB_BYTES_FP16 = 20;  // fp16 路径单元素 UB 占用：输入/输出双缓冲 + 3 个 fp32 临时
constexpr int64_t GELU_MAX_UB_TILE = 4096;  // kernel 单次 UB 处理的元素数上限（兜底保护）

struct GeluTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
