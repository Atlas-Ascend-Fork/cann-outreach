/**
 * @file    inplace_rsqrt_op_kernel.c
 * @brief   Ascend C 实现：InplaceRsqrt 原位算子
 *
 * 算子定义：
 *   - 名称        : inplace_rsqrt
 *   - 功能        : self = 1/sqrt(self)，原位（in-place）计算并覆盖输入张量
 *   - 输入/输出   : self  4 维张量 [N4, N3, N2, N1]，float16(half)，ND 格式
 *                   （既是输入也是输出，计算结果直接写回 self 的内存）
 *
 * 实现说明：
 *   - 4 维逐元素运算等价于对 N4*N3*N2*N1 个元素做 1 维处理，
 *     元素总数由 host tiling 计算并经 GetTilingParam 下发。
 *   - 逐元素计算调用 Ascend C 内置高阶 API Rsqrt，其底层映射到
 *     vrsqrt 向量指令；分块大小 BLOCK_SIZE 为编译期常量，
 *     while 循环批量向量化处理任意长度，避免标量循环。
 *   - 原位语义：计算结果 DataCopy 写回 self 的原地址，覆盖输入。
 *     GM 上读与写使用同一缓冲区，每块在读完并计算完后才写回同一位置，
 *     块与块之间地址不重叠，原位写回安全。
 *   - ND 格式为普通连续内存，逐元素运算无需格式转换。
 *   - 数学上 1/sqrt(x) 定义域为 x > 0，x <= 0 时结果为 NaN，
 *     与硬件指令行为一致。
 */
#include "kernel_operator.h"
#include "inplace_rsqrt_tiling_data.h"

using namespace AscendC;

#define BLOCK_SIZE 4096  // 每块处理元素数

__aicore__ inline void InplaceRsqrtKernel(__gm__ half *self, uint32_t size)
{
    TPipe pipe;
    TQue<QuePos::AQ, 1, BLOCK_SIZE, DataType::HALF> selfQueue;  // self 块（原位）

    pipe.InitBuffer(selfQueue, BLOCK_SIZE);

    uint32_t offset = 0;
    while (offset < size) {
        uint32_t remain  = size - offset;
        uint32_t copyLen = remain < BLOCK_SIZE ? remain : BLOCK_SIZE;

        DataCopy(selfQueue, self + offset, copyLen);      // GM -> local
        Rsqrt(selfQueue, selfQueue, copyLen);             // self = 1/sqrt(self)（vrsqrt）
        DataCopy(self + offset, selfQueue, copyLen);      // local -> GM（原位写回）

        offset += copyLen;
    }
}

/**
 * @brief 算子入口
 * @param self 输入/输出张量 [N4, N3, N2, N1]，float16，原位覆盖
 */
extern "C" __global__ void inplace_rsqrt(__gm__ half *self)
{
    InplaceRsqrtTilingData *tiling = (InplaceRsqrtTilingData *)GetTilingParam();
    InplaceRsqrtKernel(self, tiling->size);
}
