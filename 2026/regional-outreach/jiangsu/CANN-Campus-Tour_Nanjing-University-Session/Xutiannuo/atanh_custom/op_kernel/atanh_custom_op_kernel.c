/**
 * @file    atanh_custom_op_kernel.c
 * @brief   Ascend C 实现：atanh_custom 反双曲正切算子
 *
 * 算子定义：
 *   - 名称        : atanh_custom
 *   - 功能        : z = atanh(x)，逐元素反双曲正切
 *   - 输入        : x  4 维张量 [N4, N3, N2, N1]，float16(half)，ND 格式
 *   - 输出        : z  4 维张量 [N4, N3, N2, N1]，float16(half)，ND 格式
 *
 * 实现说明：
 *   - 4 维逐元素运算等价于对 N4*N3*N2*N1 个元素做 1 维处理，
 *     元素总数由 host tiling 计算并经 GetTilingParam 下发。
 *   - 采用“分块 DataCopy -> Atanh -> DataCopy 写回”的向量核流水线写法，
 *     分块大小 BLOCK_SIZE 为编译期常量，循环处理任意长度，
 *     末尾不足一块的部分由 DataCopy 按实际长度处理。
 *   - 逐元素计算直接调用 Ascend C 内置高阶 API Atanh。
 *   - ND 格式为普通连续内存，逐元素运算无需格式转换。
 */
#include "kernel_operator.h"
#include "atanh_custom_tiling_data.h"

using namespace AscendC;

#define BLOCK_SIZE 4096  // 每块处理元素数

__aicore__ inline void AtanhCustom(__gm__ half *x, __gm__ half *z, uint32_t size)
{
    TPipe pipe;
    TQue<QuePos::AQ, 1, BLOCK_SIZE, DataType::HALF> xQueue;  // x 块
    TQue<QuePos::CC, 1, BLOCK_SIZE, DataType::HALF> zQueue;  // z 块

    pipe.InitBuffer(xQueue, BLOCK_SIZE);
    pipe.InitBuffer(zQueue, BLOCK_SIZE);

    uint32_t offset = 0;
    while (offset < size) {
        uint32_t remain  = size - offset;
        uint32_t copyLen = remain < BLOCK_SIZE ? remain : BLOCK_SIZE;

        DataCopy(xQueue, x + offset, copyLen);  // GM -> local
        Atanh(zQueue, xQueue, copyLen);         // 逐元素 atanh
        DataCopy(z + offset, zQueue, copyLen);  // local -> GM

        offset += copyLen;
    }
}

/**
 * @brief 算子入口
 * @param x 输入张量 [N4, N3, N2, N1]，float16
 * @param z 输出张量 [N4, N3, N2, N1]，float16
 */
extern "C" __global__ void atanh_custom(__gm__ half *x, __gm__ half *z)
{
    AtanhCustomTilingData *tiling = (AtanhCustomTilingData *)GetTilingParam();
    AtanhCustom(x, z, tiling->size);
}
