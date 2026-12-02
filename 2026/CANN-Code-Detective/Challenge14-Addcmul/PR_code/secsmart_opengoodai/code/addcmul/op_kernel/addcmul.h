/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
    {
        // 属性 value 经 tilingData 下发到 kernel 侧
        this->value_ = tilingData->value;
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
        inputGMIn.SetGlobalBuffer((__gm__ T*)input + blockIdx * baseFactor, this->blockLength_);
        inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + blockIdx * baseFactor, this->blockLength_);
        inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + blockIdx * baseFactor, this->blockLength_);
        outputGMY.SetGlobalBuffer((__gm__ T*)y + blockIdx * baseFactor, this->blockLength_);
        // 为队列分配 UB 内存（双缓冲）
        pipe.InitBuffer(inputQueueIn, BUFFER_NUM, this->ubLength_ * sizeof(T));
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, this->ubLength_ * sizeof(T));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, this->ubLength_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->ubLength_ * sizeof(T));
        // 为复合计算临时张量分配 UB 内存
        pipe.InitBuffer(tmpValueBuf, this->ubLength_ * sizeof(T));
        pipe.InitBuffer(tmpMulBuf, this->ubLength_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (this->blockLength_ <= 0 || this->ubLength_ <= 0) {
            return;
        }
        // value 掩码仅生成一次，各轮循环复用
        int64_t loopCount = this->blockLength_ / this->ubLength_;
        int64_t tailNum = this->blockLength_ % this->ubLength_;
        int64_t totalLoop = loopCount + (tailNum > 0 ? 1 : 0);
        if (totalLoop == 0) {
            return;
        }
        LocalTensor<T> valueT = tmpValueBuf.Get<T>();
        Duplicate(valueT, (T)this->value_, static_cast<int32_t>(this->ubLength_));
        // 三级流水：CopyIn(i+1) 的 MTE2 与 Compute/CopyOut(i) 的 VEC/MTE3 并行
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
        LocalTensor<T> inLocal = inputQueueIn.AllocTensor<T>();
        LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
        LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
        if ((currentNum * sizeof(T)) % 32 == 0) {
            DataCopy(inLocal, inputGMIn[progress * this->ubLength_], static_cast<uint32_t>(currentNum));
            DataCopy(x1Local, inputGMX1[progress * this->ubLength_], static_cast<uint32_t>(currentNum));
            DataCopy(x2Local, inputGMX2[progress * this->ubLength_], static_cast<uint32_t>(currentNum));
        } else {
            // 尾块不足 32B 对齐时使用 DataCopyPad（DataCopyExtParams 为 5 参构造）
            DataCopyPad(inLocal, inputGMIn[progress * this->ubLength_],
                DataCopyExtParams(1U, static_cast<uint32_t>(currentNum * sizeof(T)), 0U, 0U, 0U),
                DataCopyPadExtParams<T>{false, 0U, 0U, (T)0});
            DataCopyPad(x1Local, inputGMX1[progress * this->ubLength_],
                DataCopyExtParams(1U, static_cast<uint32_t>(currentNum * sizeof(T)), 0U, 0U, 0U),
                DataCopyPadExtParams<T>{false, 0U, 0U, (T)0});
            DataCopyPad(x2Local, inputGMX2[progress * this->ubLength_],
                DataCopyExtParams(1U, static_cast<uint32_t>(currentNum * sizeof(T)), 0U, 0U, 0U),
                DataCopyPadExtParams<T>{false, 0U, 0U, (T)0});
        }
        inputQueueIn.EnQue(inLocal);
        inputQueueX1.EnQue(x1Local);
        inputQueueX2.EnQue(x2Local);
    }

    __aicore__ inline void Compute(int64_t currentNum)
    {
        // y = input + value * x1 * x2：Mul 计算 x1*x2，Mul 乘 value，Add 加 input
        int32_t num = static_cast<int32_t>(currentNum);
        LocalTensor<T> inLocal = inputQueueIn.DeQue<T>();
        LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
        LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
        LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
        LocalTensor<T> valueT = tmpValueBuf.Get<T>();
        LocalTensor<T> mulT = tmpMulBuf.Get<T>();
        Mul(mulT, x1Local, x2Local, num);  // x1 * x2
        Mul(mulT, mulT, valueT, num);      // value * x1 * x2
        Add(yLocal, inLocal, mulT, num);   // input + value * x1 * x2
        outputQueueY.EnQue<T>(yLocal);
        inputQueueIn.FreeTensor(inLocal);
        inputQueueX1.FreeTensor(x1Local);
        inputQueueX2.FreeTensor(x2Local);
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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueIn;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMIn;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<T> outputGMY;

    // 复合计算临时张量
    TBuf<QuePosition::VECCALC> tmpValueBuf;
    TBuf<QuePosition::VECCALC> tmpMulBuf;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 1.0f;
};

} // namespace NsAddcmul
#endif // ADDCMUL_H
