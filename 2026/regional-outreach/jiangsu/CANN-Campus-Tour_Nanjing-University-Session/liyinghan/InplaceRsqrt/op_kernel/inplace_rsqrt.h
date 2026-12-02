/*!
 * \file inplace_rsqrt.h
 * \brief InplaceRsqrt kernel 实现：self = 1 / sqrt(self)（原位）
 *
 * 编程模型：TPipe + TQue，BUFFER_NUM = 2 双缓冲。
 * 每个 tile 的处理顺序：
 *   1. GM -> UB：把 self 的一个 tile 搬入 LocalTensor；
 *   2. UB 内原位计算：Rsqrt(x, x, n)（底层 vrsqrt 向量指令，整块处理，无标量循环）；
 *   3. UB -> GM：把同一个 LocalTensor 写回 self 的**同一偏移**。
 * 整个流程只申请一份 UB 缓冲（原位优势），不产生第二个输出张量。
 */
#ifndef INPLACE_RSQRT_H
#define INPLACE_RSQRT_H

#include "kernel_operator.h"
#include "inplace_rsqrt_tiling_data.h"

namespace NsInplaceRsqrt {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;         // 双缓冲
constexpr int32_t ALIGN_NUM = 16;         // 32B = 16 * sizeof(half)

template <typename T>
class InplaceRsqrt {
public:
    __aicore__ inline InplaceRsqrt() = default;

    __aicore__ inline void Init(GM_ADDR self, const InplaceRsqrtTilingData *tilingData)
    {
        const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        const int64_t remainder = tilingData->totalNum - tilingData->blockFactor * blockIdx;
        blockLength_ = (remainder > tilingData->blockFactor) ? tilingData->blockFactor : remainder;
        if (blockLength_ < 0) {
            blockLength_ = 0;
        }
        ubLength_ = tilingData->ubFactor;
        if (ubLength_ <= 0) {
            ubLength_ = 1;
        }
        selfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(self) +
                                    tilingData->blockFactor * blockIdx,
                                blockLength_);
        pipe_.InitBuffer(inQueue_, BUFFER_NUM, ubLength_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ <= 0) {
            return;
        }
        const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
        for (int64_t i = 0; i < loopCount; ++i) {
            const int64_t offset = i * ubLength_;
            const int64_t curNum =
                (blockLength_ - offset > ubLength_) ? ubLength_ : (blockLength_ - offset);
            LocalTensor<T> xLocal = inQueue_.AllocTensor<T>();
            CopyIn(xLocal, offset, curNum);     // GM -> UB
            Compute(xLocal, curNum);            // UB 内原位计算
            CopyOut(xLocal, offset, curNum);    // UB -> GM（同一偏移）
            inQueue_.FreeTensor(xLocal);
        }
    }

private:
    __aicore__ inline void CopyIn(const LocalTensor<T> &xLocal, int64_t offset, int64_t curNum)
    {
        if (curNum % ALIGN_NUM == 0) {
            DataCopy(xLocal, selfGm_[offset], static_cast<int32_t>(curNum));
        } else {
            DataCopyExtParams copyParams{1U, static_cast<uint32_t>(curNum * sizeof(T)), 0U, 0U, 0U};
            DataCopyPadExtParams<T> padParams{false, 0U, 0U, 0U};
            DataCopyPad(xLocal, selfGm_[offset], copyParams, padParams);
        }
    }

    __aicore__ inline void Compute(const LocalTensor<T> &xLocal, int64_t curNum)
    {
        // 关键：dst 和 src 是同一块 LocalTensor —— 原位计算 1/sqrt(x)
        // Rsqrt 走 Ascend 向量单元（底层 vrsqrt），一次处理整块数据，无标量逐元素循环。
        // 若需手工控制 mask / repeat，可等价改写为：
        //   vrsqrt(xLocal.GetPhyAddr(), xLocal.GetPhyAddr(), mask, repeatTimes, ...);
        Rsqrt(xLocal, xLocal, static_cast<int32_t>(curNum));
    }

    __aicore__ inline void CopyOut(const LocalTensor<T> &xLocal, int64_t offset, int64_t curNum)
    {
        if (curNum % ALIGN_NUM == 0) {
            DataCopy(selfGm_[offset], xLocal, static_cast<int32_t>(curNum));
        } else {
            DataCopyExtParams copyParams{1U, static_cast<uint32_t>(curNum * sizeof(T)), 0U, 0U, 0U};
            DataCopyPad(selfGm_[offset], xLocal, copyParams);
        }
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue_;
    GlobalTensor<T> selfGm_;      // 原位：读写同一块 GM
    int64_t blockLength_ = 0;     // 本核元素数
    int64_t ubLength_ = 0;        // 单次 UB 处理元素数
};

}  // namespace NsInplaceRsqrt

#endif  // INPLACE_RSQRT_H
