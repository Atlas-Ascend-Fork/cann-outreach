/**
 * @file    relu_custom_op_kernel.c
 * @brief   Ascend C 实现：relu_custom 激活函数算子
 *
 * 算子定义：
 *   - 名称        : relu_custom
 *   - 功能        : z = relu(x) = max(x, 0)，逐元素修正线性单元
 *   - 输入        : x  4 维张量 [N4, N3, N2, N1]，float16(half)，ND 格式
 *   - 输出        : z  4 维张量 [N4, N3, N2, N1]，float16(half)，ND 格式
 *
 * 实现说明：
 *   - 4 维逐元素运算等价于对 N4*N3*N2*N1 个元素做 1 维处理，
 *     元素总数由 host tiling 计算并经 GetTilingParam 下发。
 *   - 采用“分块 DataCopy -> Max(x, 0) -> DataCopy 写回”的向量核流水线写法，
 *     分块大小 BLOCK_SIZE 为编译期常量，循环处理任意长度，
 *     末尾不足一块的部分由 DataCopy 按实际长度处理。
 *   - ReLU 通过 Ascend C 的 Max(x, scalar) 逐元素取 max(x, 0) 实现；
 *     零常量通过 duplicate 写入 local 张量后按向量做最大值运算。
 *   - ND 格式为普通连续内存，逐元素运算无需格式转换。
 */
#include "kernel_operator.h"
#include "relu_custom_tiling_data.h"

using namespace AscendC;

#define BLOCK_SIZE 4096  // 每块处理元素数

__aicore__ inline void ReluCustom(__gm__ half *x, __gm__ half *z, uint32_t size)
{
    TPipe pipe;
    TQue<QuePos::AQ, 1, BLOCK_SIZE, DataType::HALF> xQueue;  // x 块
    TQue<QuePos::CC, 1, BLOCK_SIZE, DataType::HALF> zQueue;  // z 块

    pipe.InitBuffer(xQueue, BLOCK_SIZE);
    pipe.InitBuffer(zQueue, BLOCK_SIZE);

    LocalTensor<half> zeroTensor = pipe.AllocTensor<half>();  // 零常量张量
    const half zeroVal = (half)0.0f;
    Duplicate(zeroTensor, zeroVal, BLOCK_SIZE);

    uint32_t offset = 0;
    while (offset < size) {
        uint32_t remain  = size - offset;
        uint32_t copyLen = remain < BLOCK_SIZE ? remain : BLOCK_SIZE;

        DataCopy(xQueue, x + offset, copyLen);          // GM -> local
        Max(zQueue, xQueue, zeroTensor, copyLen);       // z = max(x, 0)
        DataCopy(z + offset, zQueue, copyLen);          // local -> GM

        offset += copyLen;
    }
}

/**
 * @brief 算子入口
 * @param x 输入张量 [N4, N3, N2, N1]，float16
 * @param z 输出张量 [N4, N3, N2, N1]，float16
 */
extern "C" __global__ void relu_custom(__gm__ half *x, __gm__ half *z)
{
    ReluCustomTilingData *tiling = (ReluCustomTilingData *)GetTilingParam();
    ReluCustom(x, z, tiling->size);
}
