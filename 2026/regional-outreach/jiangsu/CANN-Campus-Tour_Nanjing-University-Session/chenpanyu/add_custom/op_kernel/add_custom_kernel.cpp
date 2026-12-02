/**
 * @file    add_custom_kernel.cpp
 * @brief   add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 算子功能：z = x + y（逐元素加法）
 * 数据类型：float16；数据格式：ND；形状：2 维 [N2, N1]
 *
 * 实现思路：
 *   1. 从 Tiling 数据中读取总元素个数与 AI Core 数量，
 *      按 Core 均分（最后一个 Core 承担余数），由 GetBlockDim()
 *      确定本 Core 的处理区间 [offset, offset + curSize)；
 *   2. 本 Core 区间内按 BLOCK_SIZE 个元素分块循环：
 *      ① DataCopy：GM -> L1（搬入 x、y）
 *      ② Add：     L1 -> L1（向量加法 z = x + y）
 *      ③ DataCopy：L1 -> GM（搬出 z）
 *   3. 释放 L1 缓冲并等待本 Core 计算完成。
 */
#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

/**
 * @brief 逐元素加法 Kernel 主体
 *
 * @tparam BLOCK_SIZE  单块处理的元素个数（half 类型）
 * @param x            输入张量 x 的 GM 地址
 * @param y            输入张量 y 的 GM 地址
 * @param z            输出张量 z 的 GM 地址
 * @param tilingData   Tiling 数据指针（GM 地址反序列化而来）
 */
template <uint32_t BLOCK_SIZE>
__aicore__ void AddCustomKernel(const GM_ADDR x, const GM_ADDR y, GM_ADDR z,
                                const AddCustomTilingData *tilingData)
{
    // 1. 计算本 Core 的工作区间
    uint32_t coreIdx = GetBlockDim();
    uint32_t coreCount = tilingData->coreCount;
    uint64_t totalSize = tilingData->totalSize;
    uint64_t perCoreSize = totalSize / coreCount;
    uint64_t offset = static_cast<uint64_t>(coreIdx) * perCoreSize;
    // 最后一个 Core 承担均分余数，保证所有元素都被处理
    uint64_t curSize = (coreIdx == coreCount - 1) ? (totalSize - offset) : perCoreSize;

    const __gm__ half *gx = x;
    const __gm__ half *gy = y;
    __gm__ half *gz = z;

    // 2. 分配 L1 缓冲：x、y 为输入缓冲，z 为输出缓冲
    constexpr auto xType = PipeMemType::LOCAL_IN;
    constexpr auto yType = PipeMemType::LOCAL_IN;
    constexpr auto zType = PipeMemType::LOCAL_OUT;
    TensorList<half, half, half> tensorList{pipe, xType, yType, zType};
    pipe.InitBuffer(tensorList, 1, 1, 1);
    pipe.EnsureBufferSpatials(tensorList[0], BLOCK_SIZE);
    pipe.EnsureBufferSpatials(tensorList[1], BLOCK_SIZE);
    pipe.EnsureBufferSpatials(tensorList[2], BLOCK_SIZE);

    auto xTensor = tensorList[0];
    auto yTensor = tensorList[1];
    auto zTensor = tensorList[2];

    // 3. 分块处理：数据搬运 + 向量计算
    //    尾部不足 BLOCK_SIZE 的部分直接按实际长度处理，
    //    向量指令内部自动处理非对齐尾部。
    uint64_t blockOffset = 0;
    while (blockOffset < curSize) {
        uint64_t remain = curSize - blockOffset;
        uint64_t copySize = (remain > BLOCK_SIZE) ? BLOCK_SIZE : remain;

        // 3.1 GM -> L1：搬入 x、y
        DataCopy(xTensor[0], gx + offset + blockOffset, copySize);
        DataCopy(yTensor[0], gy + offset + blockOffset, copySize);

        // 3.2 向量计算：z = x + y
        Add(zTensor[0], xTensor[0], yTensor[0], copySize);

        // 3.3 L1 -> GM：搬出 z
        DataCopy(gz + offset + blockOffset, zTensor[0], copySize);

        blockOffset += copySize;
    }

    // 4. 释放缓冲并等待本 Core 计算完成
    pipe.DestroyBuffer(tensorList);
    (void)pipe.WaitFinish();
}

/**
 * @brief Kernel 入口函数
 *
 * 函数名必须与算子定义文件 add_custom_def.yaml 中 kernel.func 一致。
 *
 * @param x      输入张量 x 的 GM 地址
 * @param y      输入张量 y 的 GM 地址
 * @param z      输出张量 z 的 GM 地址
 * @param tiling Tiling 数据的 GM 地址
 */
extern "C" __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    const AddCustomTilingData *tilingData = reinterpret_cast<const AddCustomTilingData *>(tiling);

    // 单块 32K 个 half 元素（64KB），三个缓冲共 192KB，
    // 在 Ascend910 / Ascend910B 的 L1 容量限制之内
    AddCustomKernel<32 * 1024>(x, y, z, tilingData);
}
