/**
 * @file relu_kernel.cpp
 * @brief Relu 算子 Kernel 侧实现（Ascend C）。
 *
 * 功能：y[i] = max(x[i], 0)，逐元素原地无损计算。
 * 规格：输入 / 输出各 1 个；float16；数据格式 ND；shape 为 4 维 [N4, N3, N2, N1]。
 *
 * 实现要点：
 *   1. 多核并行：每个 AI Core 通过 GetBlockIdx() 认领连续的 numPerCore 个元素；
 *   2. 核内分块：按 Tiling 下发的 tileLength 切分，使用 TQue 双缓冲（BUFFER_NUM = 2）
 *      实现 CopyIn / Compute / CopyOut 流水；
 *   3. 尾块处理：最后一个核的尾块长度可能不是 32B 对齐，使用 DataCopyPad 完成
 *      非对齐搬运；对齐的整块仍使用 DataCopy，保证搬运效率；
 *   4. 计算：直接调用 Ascend C 向量指令 Relu（等价于 max(x, 0)），单指令完成逐元素计算。
 */
#include "kernel_operator.h"

#include "../op_host/relu_tiling.h"

namespace {
// 队列深度（双缓冲）
constexpr int32_t kBufferNum = 2;

/**
 * @brief Relu Kernel 主体。
 */
class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    /**
     * @brief 初始化：读取 Tiling 参数、绑定 GM 地址、申请 UB Buffer。
     * @param [in] x      输入 GM 地址（float16）
     * @param [in] y      输出 GM 地址（float16）
     * @param [in] tiling Tiling 数据 GM 地址（ReluTilingData）
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
    {
        __gm__ relu::ReluTilingData *tilingData =
            reinterpret_cast<__gm__ relu::ReluTilingData *>(tiling);
        blockNum_ = tilingData->blockNum;
        numPerCore_ = tilingData->numPerCore;
        tileLength_ = tilingData->tileLength;
        if (tileLength_ == 0U) {
            tileLength_ = relu::kAlignElements;
        }

        // 各核认领的元素个数：除最后一个核为 tailNumLastCore 外，其余均为 numPerCore
        const uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (blockIdx >= blockNum_) {
            coreLength_ = 0U;
        } else if (blockIdx + 1U < blockNum_) {
            coreLength_ = numPerCore_;
        } else {
            coreLength_ = tilingData->tailNumLastCore;
        }

        // 绑定 GM：第 blockIdx 个核负责 [blockIdx * numPerCore, +coreLength)
        const uint64_t gmOffset = static_cast<uint64_t>(blockIdx) * static_cast<uint64_t>(numPerCore_);
        if (coreLength_ > 0U) {
            xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + gmOffset, coreLength_);
            yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + gmOffset, coreLength_);
        } else {
            xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), 0U);
            yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), 0U);
        }

        // 每个 Buffer 大小为 tileLength * sizeof(half)，输入 / 输出各双缓冲
        pipe_.InitBuffer(inQueueX_, kBufferNum, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueueY_, kBufferNum, tileLength_ * sizeof(half));
    }

    /**
     * @brief 主体流程：按 tile 依次执行 CopyIn -> Compute -> CopyOut。
     */
    __aicore__ inline void Process()
    {
        if (coreLength_ == 0U) {
            return;
        }
        const uint32_t tileNum = (coreLength_ + tileLength_ - 1U) / tileLength_;
        for (uint32_t i = 0U; i < tileNum; ++i) {
            const uint32_t offset = i * tileLength_;
            const uint32_t count =
                ((i + 1U) == tileNum) ? (coreLength_ - offset) : tileLength_;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    /**
     * @brief GM -> UB 搬运，尾块使用 DataCopyPad 处理非对齐长度。
     */
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t count)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        if (count == tileLength_) {
            AscendC::DataCopy(xLocal, xGm_[offset], count);
        } else {
            AscendC::DataCopyExtParams copyParams{1U, static_cast<uint32_t>(count * sizeof(half)), 0U, 0U};
            AscendC::DataCopyPadExtParams<half> padParams{false, 0U, 0U, 0};
            AscendC::DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        }
        inQueueX_.EnQue(xLocal);
    }

    /**
     * @brief UB 内计算：y = max(x, 0)。
     */
    __aicore__ inline void Compute(uint32_t count)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = outQueueY_.AllocTensor<half>();
        AscendC::Relu(yLocal, xLocal, count);
        outQueueY_.EnQue<half>(yLocal);
        inQueueX_.FreeTensor(xLocal);
    }

    /**
     * @brief UB -> GM 搬运，尾块使用 DataCopyPad 处理非对齐长度。
     */
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t count)
    {
        AscendC::LocalTensor<half> yLocal = outQueueY_.DeQue<half>();
        if (count == tileLength_) {
            AscendC::DataCopy(yGm_[offset], yLocal, count);
        } else {
            AscendC::DataCopyExtParams copyParams{1U, static_cast<uint32_t>(count * sizeof(half)), 0U, 0U};
            AscendC::DataCopyPad(yGm_[offset], yLocal, copyParams);
        }
        outQueueY_.FreeTensor(yLocal);
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> inQueueX_;
    AscendC::TQue<AscendC::TPosition::VECOUT, kBufferNum> outQueueY_;
    AscendC::GlobalTensor<half> xGm_;
    AscendC::GlobalTensor<half> yGm_;
    uint32_t blockNum_ = 0U;
    uint32_t numPerCore_ = 0U;
    uint32_t tileLength_ = 0U;
    uint32_t coreLength_ = 0U;
};
}  // namespace

/**
 * @brief Relu Kernel 入口（框式调用方式：<<<blockDim, nullptr, stream>>>）。
 */
extern "C" __global__ __aicore__ void relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    KernelRelu op;
    op.Init(x, y, tiling);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
/**
 * @brief Kernel 下发封装：供 Host 侧在真机 / 仿真模式下调用。
 */
void relu_custom_do(uint32_t blockDim, void *stream, uint8_t *x, uint8_t *y, uint8_t *tiling)
{
    relu_custom<<<blockDim, nullptr, stream>>>(x, y, tiling);
}
#endif
