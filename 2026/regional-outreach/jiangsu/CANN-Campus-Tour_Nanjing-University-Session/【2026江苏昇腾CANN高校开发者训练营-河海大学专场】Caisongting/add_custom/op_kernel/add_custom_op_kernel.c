/**
 * @file    add_custom_op_kernel.c
 * @brief   Ascend C 实现：add_custom 逐元素加法算子
 *
 * 算子定义：
 *   - 名称        : add_custom
 *   - 功能        : z = x + y（逐元素加法）
 *   - 输入        : x, y  两个 2 维张量 [N2, N1]，float16(half)，ND 格式
 *   - 输出        : z     2 维张量 [N2, N1]，float16(half)，ND 格式
 *
 * 实现说明：
 *   - 2 维 [N2, N1] 的逐元素加法等价于对 N2*N1 个元素做 1 维加法，
 *     因此 kernel 只需处理展平后的元素总数（由 host tiling 计算得到）。
 *   - 采用“分块(DataCopy) -> Add -> DataCopy 写回”的向量核流水线写法，
 *     分块大小 BLOCK_SIZE 为编译期常量，循环处理任意长度，末尾不足一块的部分
 *     由 DataCopy 按实际长度处理，保证任意 N2*N1 均正确。
 *   - 数据格式为 ND（普通连续内存），无需转置。
 */
#include "kernel_operator.h"
#include "add_custom_tiling_data.h"

using namespace AscendC;

#define BLOCK_SIZE 4096  // 每块处理元素数（2 维逐元素加法按展平长度处理）

__aicore__ inline void AddCustom(__gm__ half *x, __gm__ half *y, __gm__ half *z, uint32_t size)
{
    TPipe pipe;
    TQue<QuePos::AQ, 1, BLOCK_SIZE, DataType::HALF> aQueue;  // x 块
    TQue<QuePos::BQ, 1, BLOCK_SIZE, DataType::HALF> bQueue;  // y 块
    TQue<QuePos::CC, 1, BLOCK_SIZE, DataType::HALF> cQueue;  // z 块

    pipe.InitBuffer(aQueue, BLOCK_SIZE);
    pipe.InitBuffer(bQueue, BLOCK_SIZE);
    pipe.InitBuffer(cQueue, BLOCK_SIZE);

    uint32_t offset = 0;
    while (offset < size) {
        uint32_t remain  = size - offset;
        uint32_t copyLen = remain < BLOCK_SIZE ? remain : BLOCK_SIZE;

        DataCopy(aQueue, x + offset, copyLen);  // GM -> local
        DataCopy(bQueue, y + offset, copyLen);  // GM -> local
        Add(cQueue, aQueue, bQueue, copyLen);   // 向量加法 z = x + y
        DataCopy(z + offset, cQueue, copyLen);  // local -> GM

        offset += copyLen;
    }
}

/**
 * @brief 算子入口
 * @param x 输入张量 [N2, N1]，float16
 * @param y 输入张量 [N2, N1]，float16
 * @param z 输出张量 [N2, N1]，float16
 */
extern "C" __global__ void add_custom(__gm__ half *x, __gm__ half *y, __gm__ half *z)
{
    AddCustomTilingData *tiling = (AddCustomTilingData *)GetTilingParam();
    AddCustom(x, y, z, tiling->size);
}
