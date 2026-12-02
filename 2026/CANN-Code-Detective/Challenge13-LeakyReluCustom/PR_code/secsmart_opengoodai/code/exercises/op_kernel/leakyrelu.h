/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
    {
        // 属性 negative_slope 经 tilingData 下发到 kernel 侧
        this->negativeSlope_ = tilingData->negativeSlope;
        // Compute 里取 Max 还是 Min 只取决于 slope 是否大于 1：在这里用标量算一次，
        // 流水循环内只做分支判断，不在向量指令之间引入额外同步
        this->useMin_ = this->negativeSlope_ > 1.0f;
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
        // 斜率张量（half 标量 Muls 不存在，用 Mul 张量版）
        pipe.InitBuffer(tmpSlopeBuf, this->ubLength_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (this->blockLength_ <= 0 || this->ubLength_ <= 0) {
            return;
        }
        LocalTensor<T> slopeT = tmpSlopeBuf.Get<T>();
        Duplicate(slopeT, (T)this->negativeSlope_, static_cast<int32_t>(this->ubLength_));
        int64_t loopCount = this->blockLength_ / this->ubLength_;
        int64_t tailNum = this->blockLength_ % this->ubLength_;
        int64_t totalLoop = loopCount + (tailNum > 0 ? 1 : 0);
        if (totalLoop == 0) {
            return;
        }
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
        LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
        if ((currentNum * sizeof(T)) % 32 == 0) {
            DataCopy(xLocal, inputGMX[progress * this->ubLength_], static_cast<uint32_t>(currentNum));
        } else {
            // 尾块不足 32B 对齐时使用 DataCopyPad
            DataCopyPad(xLocal, inputGMX[progress * this->ubLength_],
                DataCopyExtParams(1U, static_cast<uint32_t>(currentNum * sizeof(T)), 0U, 0U, 0U),
                DataCopyPadExtParams<T>{false, 0U, 0U, (T)0});
        }
        inputQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int64_t currentNum)
    {
        // LeakyReLU：x > 0 取 x，否则取 slope * x。对任意 slope 都能用 2 条向量指令（Mul + Max/Min）得到：
        //   slope <= 1：x > 0 时 slope*x <= x，x < 0 时 slope*x >= x，所以 y = max(x, slope*x)；
        //   slope > 1 ：x > 0 时 slope*x >  x，x < 0 时 slope*x <  x，所以 y = min(x, slope*x)。
        // slope > 1 时若仍取 max，正半轴会得到 slope*x、负半轴会得到 x，两头都不是 LeakyReLU；
        // slope == 1 时 max 与 min 等价，归入 Max 分支。
        // useMin_ 是 Init 里算好的标量；half 标量 Muls 不存在，斜率张量在 Process 启动时生成一次
        int32_t num = static_cast<int32_t>(currentNum);
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
        LocalTensor<T> slopeT = tmpSlopeBuf.Get<T>();
        Mul(yLocal, xLocal, slopeT, num); // slope * x
        if (this->useMin_) {
            Min(yLocal, xLocal, yLocal, num); // slope > 1：min(x, slope*x)（dst 与 src2 重叠）
        } else {
            Max(yLocal, xLocal, yLocal, num); // slope <= 1：max(x, slope*x)（dst 与 src2 重叠）
        }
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

    TBuf<QuePosition::VECCALC> tmpSlopeBuf;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float negativeSlope_ = 0.01f;
    bool useMin_ = false;  // negativeSlope_ > 1 时为 true，Compute 走 Min 分支
};

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
