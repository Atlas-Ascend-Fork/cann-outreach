// ------------------------------------------------------------------------------
// add_custom 算子 Kernel 实现 (Ascend C)
//
// 功能   : z = x + y，逐元素加法
// 输入   : x, y —— 2 维 float16, ND
// 输出   : z    —— 2 维 float16, ND（形状与输入一致）
//
// 实现思路:
//   算子为逐元素运算，x 与 y 形状一致，故只需处理 totalSize = N2 * N1 个元素。
//   Host 侧 tiling 已把 totalSize 切分为 blockNum 个 block（前 blockNum-1 个
//   大小为 blockDim，最后尾块大小为 tailDim）。Kernel 按 block 循环：
//     GM -> L1 (DataCopy) -> 向量加法 -> L1 -> GM (DataCopy)
//   以 block 为单位处理可避免一次性占用过多 L1 缓冲，支持任意大小的张量。
//
// 说明:
//   - AddCustomTilingData 结构体定义在 op_host/op_tiling/add_custom_tiling.h，
//     Host 与 Kernel 共享，Kernel 通过 TilingData::GetTiling<T>() 读取。
//   - half 类型对应 float16。
// ------------------------------------------------------------------------------

#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;
using namespace ge;

// 单个 AI Core 上的逐元素加法核函数
__aicore__ inline void AddCustomKernel(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                       const AddCustomTilingData &tiling) {
    TPipe pipe;

    // 分配 L1 本地缓冲：每个 block 各占 blockDim 个元素
    LocalTensor<LocalTensor::A> xLocal = pipe.AllocLocalBuffer<LocalTensor::A>(tiling.blockDim);
    LocalTensor<LocalTensor::A> yLocal = pipe.AllocLocalBuffer<LocalTensor::A>(tiling.blockDim);
    LocalTensor<LocalTensor::C> zLocal = pipe.AllocLocalBuffer<LocalTensor::C>(tiling.blockDim);

    uint32_t offset = 0;   // 当前 block 在张量中的起始元素偏移
    for (uint32_t i = 0; i < tiling.blockNum; ++i) {
        // 前 blockNum-1 个 block 大小为 blockDim，最后尾块为 tailDim
        const uint32_t curSize = (i < tiling.blockNum - 1) ? tiling.blockDim : tiling.tailDim;

        // 1) GM -> L1：读取 x、y 的当前 block
        DataCopy(xLocal, x + offset, curSize);
        DataCopy(yLocal, y + offset, curSize);

        // 2) 向量逐元素加法
        zLocal = xLocal + yLocal;

        // 3) L1 -> GM：写出 z 的当前 block
        DataCopy(z + offset, zLocal, curSize);

        offset += curSize;
    }

    // 释放本地缓冲
    pipe.FreeLocalBuffer(xLocal);
    pipe.FreeLocalBuffer(yLocal);
    pipe.FreeLocalBuffer(zLocal);
}

// 算子入口：解析 tiling 数据并调用核函数
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z) {
    TBuf<8192> tBuf;
    TilingData tiling;
    tiling.GetTiling(tBuf);

    const AddCustomTilingData &td = tiling.GetTiling<AddCustomTilingData>();
    AddCustomKernel(x, y, z, td);
}
