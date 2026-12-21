#ifndef ADD_CUSTOM_H_
#define ADD_CUSTOM_H_

#include "kernel_operator.h"

namespace AddCustomKernel {

using namespace AscendC;

constexpr uint32_t ADD_CUSTOM_BASE_DEPTH = 1;

// AddCustom 核函数类，支持 fp16 逐元素加法（ND 格式，2 维输入）。
// 输入 x、y 和输出 z 均按 ND 连续存储，整体按一维元素流处理。
template <typename T>
class AddCustom {
public:
    __aicore__ inline AddCustom() {}
    __aicore__ inline ~AddCustom() {}

    __aicore__ inline void Init(GM_ADDR xGm, GM_ADDR yGm, GM_ADDR zGm,
                               uint64_t totalElementNum, uint32_t repeatTimes,
                               uint32_t calcLength)
    {
        xGm_ = xGm;
        yGm_ = yGm;
        zGm_ = zGm;
        totalElementNum_ = totalElementNum;
        repeatTimes_ = repeatTimes;
        calcLength_ = calcLength;

        xQueue_.InitBuffer(ADD_CUSTOM_BASE_DEPTH, calcLength_ * sizeof(T));
        yQueue_.InitBuffer(ADD_CUSTOM_BASE_DEPTH, calcLength_ * sizeof(T));
        zQueue_.InitBuffer(ADD_CUSTOM_BASE_DEPTH, calcLength_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (totalElementNum_ == 0) {
            return;
        }

        for (uint32_t i = 0; i < repeatTimes_; ++i) {
            uint64_t offset = static_cast<uint64_t>(i) * calcLength_;
            uint32_t currentLength = GetLength(offset);
            if (currentLength == 0) {
                continue;
            }

            CopyIn(offset, currentLength);
            Compute(currentLength);
            CopyOut(offset, currentLength);
        }
    }

private:
    __aicore__ inline uint32_t GetLength(uint64_t offset)
    {
        if (offset >= totalElementNum_) {
            return 0;
        }
        uint64_t remaining = totalElementNum_ - offset;
        if (remaining >= calcLength_) {
            return calcLength_;
        }
        return static_cast<uint32_t>(remaining);
    }

    __aicore__ inline void CopyIn(uint64_t offset, uint32_t length)
    {
        LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
        LocalTensor<T> yLocal = yQueue_.AllocTensor<T>();
        DataCopy(xLocal, xGm_[offset], length);
        DataCopy(yLocal, yGm_[offset], length);
        xQueue_.EnQue(xLocal);
        yQueue_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<T> xLocal = xQueue_.DeQue<T>();
        LocalTensor<T> yLocal = yQueue_.DeQue<T>();
        LocalTensor<T> zLocal = zQueue_.AllocTensor<T>();
        Add<T>(zLocal, xLocal, yLocal, length);
        zQueue_.EnQue(zLocal);
    }

    __aicore__ inline void CopyOut(uint64_t offset, uint32_t length)
    {
        LocalTensor<T> zLocal = zQueue_.DeQue<T>();
        DataCopy(zGm_[offset], zLocal, length);
        zQueue_.FreeTensor(zLocal);
        xQueue_.FreeTensor();
        yQueue_.FreeTensor();
    }

private:
    GM_ADDR xGm_;
    GM_ADDR yGm_;
    GM_ADDR zGm_;
    uint64_t totalElementNum_;
    uint32_t repeatTimes_;
    uint32_t calcLength_;

    TPipe pipe_;
    TQue<QuePosition::VECIN, ADD_CUSTOM_BASE_DEPTH> xQueue_;
    TQue<QuePosition::VECIN, ADD_CUSTOM_BASE_DEPTH> yQueue_;
    TQue<QuePosition::VECOUT, ADD_CUSTOM_BASE_DEPTH> zQueue_;
};

} // namespace AddCustomKernel

#endif // ADD_CUSTOM_H_