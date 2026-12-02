/*!
 * ile abs.h
 * rief Abs 算子 kernel 类定义
 */

#ifndef ABS_H
#define ABS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "abs_tiling_data.h"
#include "abs_tiling_key.h"

namespace NsAbs {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 4;  // 队列加深，MTE2 可提前预取更多块，流水更充分

template <typename T>
class Abs {
public:
    __aicore__ inline Abs(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData)
    {
        // 多核切分：每核基础长度 blockFactor，尾核兜底剩余元素
        int64_t coreNum = static_cast<int64_t>(GetBlockNum());
        int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        int64_t baseFactor = tilingData->blockFactor;
        this->blockLength_ = baseFactor;
        if (blockIdx == coreNum - 1) {
            this->blockLength_ = tilingData->totalNum - baseFactor * (coreNum - 1);
        }
        this->ubLength_ = tilingData->ubFactor;
        if (this->ubLength_ > this->blockLength_) {
            this->ubLength_ = this->blockLength_;
        }
        // 设置当前核的 Global Memory 起始地址（多核切分逻辑）
        inputGMX.SetGlobalBuffer((__gm__ T*)x + blockIdx * baseFactor, this->blockLength_);
        outputGMY.SetGlobalBuffer((__gm__ T*)y + blockIdx * baseFactor, this->blockLength_);
        // 为队列分配 UB 内存（双缓冲）
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->ubLength_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->ubLength_ * sizeof(T));
        // 为复合计算临时张量分配 UB 内存
        pipe.InitBuffer(tmpNegOneBuf, this->ubLength_ * sizeof(T));
        pipe.InitBuffer(tmpNegBuf, this->ubLength_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (this->blockLength_ <= 0 || this->ubLength_ <= 0) {
            return;
        }
        // 三级流水：CopyIn(i+1) 的 MTE2 与 Compute/CopyOut(i) 的 VEC/MTE3 并行
        int64_t loopCount = this->blockLength_ / this->ubLength_;
        int64_t tailNum = this->blockLength_ % this->ubLength_;
        int64_t totalLoop = loopCount + (tailNum > 0 ? 1 : 0);
        if (totalLoop == 0) {
            return;
        }
        // 预生成 -1 掩码（各轮循环复用）
        LocalTensor<T> negOneT = tmpNegOneBuf.Get<T>();
        Duplicate(negOneT, (T)-1, static_cast<int32_t>(this->ubLength_));
        CopyIn(0, this->ubLength_);
        for (int64_t i = 0; i + 1 < totalLoop; i++) {
            int64_t nextNum = (i + 1 < loopCount) ? this->ubLength_ : ((tailNum > 0) ? tailNum : this->ubLength_);
            CopyIn(i + 1, nextNum);
            Compute(this->ubLength_);
            CopyOut(i, this->ubLength_);
        }
        int64_t lastNum = (tailNum > 0) ? tailNum : this->ubLength_;
        Compute(lastNum);
        CopyOut(totalLoop - 1, lastNum);
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum)
    {
        LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
        if ((currentNum * sizeof(T)) % 32 == 0) {
            DataCopy(xLocal, inputGMX[progress * this->ubLength_], static_cast<uint32_t>(currentNum));
        } else {
            // 尾块不足 32B 对齐时使用 DataCopyPad（DataCopyExtParams 为 5 参构造）
            DataCopyPad(xLocal, inputGMX[progress * this->ubLength_],
                DataCopyExtParams(1U, static_cast<uint32_t>(currentNum * sizeof(T)), 0U, 0U, 0U),
                DataCopyPadExtParams<T>{false, 0U, 0U, (T)0});
        }
        inputQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int64_t currentNum)
    {
        // y = |x|：max(x, -x) 复合实现（预生成 -1 掩码 + Mul/Max 两条指令）
        int32_t num = static_cast<int32_t>(currentNum);
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
        LocalTensor<T> negOneT = tmpNegOneBuf.Get<T>();
        LocalTensor<T> negT = tmpNegBuf.Get<T>();
        Mul(negT, xLocal, negOneT, num);   // -x
        Max(yLocal, xLocal, negT, num);    // max(x, -x) = |x|
        outputQueueY.EnQue<T>(yLocal);
        inputQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum)
    {
        LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
        if ((currentNum * sizeof(T)) % 32 == 0) {
            DataCopy(outputGMY[progress * this->ubLength_], yLocal, static_cast<uint32_t>(currentNum));
        } else {
            // 尾块不足 32B 对齐时使用 DataCopyPad
            DataCopyPad(outputGMY[progress * this->ubLength_], yLocal,
                DataCopyExtParams(1U, static_cast<uint32_t>(currentNum * sizeof(T)), 0U, 0U, 0U));
        }
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    // 复合计算临时张量（-1 掩码预生成复用 + 负值中间结果）
    TBuf<QuePosition::VECCALC> tmpNegOneBuf;
    TBuf<QuePosition::VECCALC> tmpNegBuf;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

} // namespace NsAbs
#endif // ABS_H
