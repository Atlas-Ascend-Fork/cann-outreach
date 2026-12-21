/**
 * add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 算子功能: z = x + y（逐元素加法）
 * 约束:     x / y / z 均为 2 维张量, Shape 为 [N2, N1], 数据类型 float16, 数据格式 ND
 *
 * 实现思路:
 *   ND 格式下 x / y / z 在 GM 上均为连续内存, 2 维 [N2, N1] 可直接展平为
 *   totalLength = N2 * N1 个元素的一维序列。按 tileLength 切分为 tileNum 个
 *   tile（最后一个 tile 可能不满），通过 TPipe / TQue 将数据从 GM 搬运到 UB，
 *   调用 Add 完成逐元素加法后再搬回 GM。
 */

#include "add_custom_kernel.h"

namespace AddCustom {

template <typename DT>
ADDCUSTOM_KERNEL_CLASS();

template <typename DT>
__aicore__ inline void KernelAddCustom<DT>::Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                                 uint32_t totalLength, uint32_t tileLength)
{
    xGm.SetGlobalBuffer((__gm__ DT *)x, totalLength);
    yGm.SetGlobalBuffer((__gm__ DT *)y, totalLength);
    zGm.SetGlobalBuffer((__gm__ DT *)z, totalLength);

    // 为输入/输出队列申请 UB 缓存，缓存元素数与单 tile 元素数一致
    pipe.InitBuffer(inputQueueX, ADD_CUSTOM_BASE_DEPTH, tileLength * sizeof(DT));
    pipe.InitBuffer(inputQueueY, ADD_CUSTOM_BASE_DEPTH, tileLength * sizeof(DT));
    pipe.InitBuffer(outputQueue, ADD_CUSTOM_BASE_DEPTH, tileLength * sizeof(DT));

    totalLength_ = totalLength;
    tileLength_ = tileLength;
    // 向上取整得到 tile 数量
    tileNum_ = (totalLength + tileLength - 1) / tileLength;
}

template <typename DT>
__aicore__ inline void KernelAddCustom<DT>::Process()
{
    for (uint32_t i = 0; i < tileNum_; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

template <typename DT>
__aicore__ inline void KernelAddCustom<DT>::CopyIn(uint32_t index)
{
    uint32_t offset = index * tileLength_;
    // 最后一个 tile 的搬入长度按剩余元素数截断
    uint32_t copyLength = (offset + tileLength_ <= totalLength_) ? tileLength_ : (totalLength_ - offset);

    LocalTensor<DT> xLocal = inputQueueX.AlloGetLocalTensor<DT>();
    LocalTensor<DT> yLocal = inputQueueY.AlloGetLocalTensor<DT>();

    DataCopy(xLocal, xGm[offset], copyLength);
    DataCopy(yLocal, yGm[offset], copyLength);
}

template <typename DT>
__aicore__ inline void KernelAddCustom<DT>::Compute(uint32_t index)
{
    uint32_t offset = index * tileLength_;
    uint32_t computeLength = (offset + tileLength_ <= totalLength_) ? tileLength_ : (totalLength_ - offset);

    LocalTensor<DT> xLocal = inputQueueX.AlloGetLocalTensor<DT>();
    LocalTensor<DT> yLocal = inputQueueY.AlloGetLocalTensor<DT>();
    LocalTensor<DT> zLocal = outputQueue.AlloGetLocalTensor<DT>();

    // 逐元素加法: zLocal = xLocal + yLocal
    Add(zLocal, xLocal, yLocal, computeLength);
}

template <typename DT>
__aicore__ inline void KernelAddCustom<DT>::CopyOut(uint32_t index)
{
    uint32_t offset = index * tileLength_;
    uint32_t copyLength = (offset + tileLength_ <= totalLength_) ? tileLength_ : (totalLength_ - offset);

    LocalTensor<DT> zLocal = outputQueue.AlloGetLocalTensor<DT>();
    // 等待 Compute 完成后，将结果从 UB 搬回 GM
    DataCopy(zGm[offset], zLocal, copyLength);
}

} // namespace AddCustom

// Kernel 入口：由编译器生成算子二进制，供 Host 侧加载。
// 本算子仅支持 float16，模板实例化为 half。
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                                 __gm__ uint8_t *workspace, uint64_t workspaceSize,
                                                 __gm__ uint8_t *tiling)
{
    // workspace 未被本算子使用，仅作占位以匹配标准 Kernel 入口签名
    (void)workspace;
    (void)workspaceSize;
    (void)tiling;

    // 从 tiling 参数中读取 totalLength 与 tileLength（Host 侧按同一布局写入）
    // 布局: [0] totalLength(uint64), [1] tileLength(uint64)
    uint64_t tilingParams[2];
    DataCopy(tilingParams, tiling, 2);

    uint32_t totalLength = static_cast<uint32_t>(tilingParams[0]);
    uint32_t tileLength = static_cast<uint32_t>(tilingParams[1]);

    AddCustom::KernelAddCustom<half> kernel;
    kernel.Init(x, y, z, totalLength, tileLength);
    kernel.Process();
}