/*!
 * \file less_equal.h
 * \brief LessEqual kernel 实现（y = x1 <= x2，bool 输出）
 *
 * 这里采用「反向判定」的写法：
 *   x1 <= x2 与 !(x2 < x1) 等价，因此先 Compare(x2, x1, LT) 求出「更小」的掩码，
 *   再用 Select 在 0/1 两个预置向量之间取值：掩码为 1（x2 < x1）取 0，否则取 1。
 * 这样做的好处是输出缓冲区不需要先整体填充，Select 直接写入 VECOUT 队列。
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t VEC_ALIGN = 256;  // Compare / Select 元素对齐粒度
constexpr int64_t DMA_UNIT = 32;    // DMA 最小对齐字节

template <typename T>
class LessEqualKernel {
public:
    __aicore__ inline LessEqualKernel() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadTile(int64_t offset, int64_t count);
    __aicore__ inline void CalcTile(int64_t count);
    __aicore__ inline void StoreTile(int64_t offset, int64_t count);

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> queX1_;
    TQue<QuePosition::VECIN, BUFFER_NUM> queX2_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queY_;
    TBuf<QuePosition::VECCALC> bufMask_;
    TBuf<QuePosition::VECCALC> bufFalse_;
    TBuf<QuePosition::VECCALC> bufTrue_;

    GlobalTensor<T> gX1_;
    GlobalTensor<T> gX2_;
    GlobalTensor<uint8_t> gY_;

    int64_t coreLength_ = 0;
    int64_t tileLength_ = 0;
    int64_t loopCount_ = 0;
};

template <typename T>
__aicore__ inline void LessEqualKernel<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                                const LessEqualTilingData* tiling)
{
    const int64_t blockStart = static_cast<int64_t>(GetBlockIdx()) * tiling->blockFactor;
    coreLength_ = tiling->blockFactor;
    if (blockStart + coreLength_ > tiling->totalNum) {
        coreLength_ = tiling->totalNum - blockStart;
    }
    if (coreLength_ <= 0) {
        coreLength_ = 0;
        loopCount_ = 0;
        return;
    }

    tileLength_ = (tiling->ubFactor < coreLength_) ? tiling->ubFactor : coreLength_;
    loopCount_ = (coreLength_ + tileLength_ - 1) / tileLength_;

    gX1_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + blockStart, coreLength_);
    gX2_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + blockStart, coreLength_);
    gY_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + blockStart, coreLength_);

    const int64_t tileBytes = (tiling->ubFactor > 0) ? tiling->ubFactor : 1;
    const int64_t bufElems = (tileBytes + VEC_ALIGN - 1) / VEC_ALIGN * VEC_ALIGN;
    const uint8_t depth = (loopCount_ > 1) ? static_cast<uint8_t>(BUFFER_NUM) : static_cast<uint8_t>(1);

    pipe_.InitBuffer(queX1_, depth, static_cast<uint32_t>(bufElems * sizeof(T)));
    pipe_.InitBuffer(queX2_, depth, static_cast<uint32_t>(bufElems * sizeof(T)));
    pipe_.InitBuffer(queY_, depth, static_cast<uint32_t>(bufElems * sizeof(uint8_t)));
    pipe_.InitBuffer(bufMask_, static_cast<uint32_t>(bufElems));
    pipe_.InitBuffer(bufFalse_, static_cast<uint32_t>(bufElems));
    pipe_.InitBuffer(bufTrue_, static_cast<uint32_t>(bufElems));
}

template <typename T>
__aicore__ inline void LessEqualKernel<T>::Process()
{
    int64_t done = 0;
    while (done < coreLength_) {
        const int64_t remain = coreLength_ - done;
        const int64_t count = (remain < tileLength_) ? remain : tileLength_;
        const int64_t aligned = (count + VEC_ALIGN - 1) / VEC_ALIGN * VEC_ALIGN;
        LoadTile(done, count);
        CalcTile(aligned);
        StoreTile(done, count);
        done += count;
    }
}

template <typename T>
__aicore__ inline void LessEqualKernel<T>::LoadTile(int64_t offset, int64_t count)
{
    LocalTensor<T> x1Local = queX1_.AllocTensor<T>();
    LocalTensor<T> x2Local = queX2_.AllocTensor<T>();
    const int64_t perDma = DMA_UNIT / static_cast<int64_t>(sizeof(T));

    if (count % perDma == 0) {
        DataCopy(x1Local, gX1_[offset], static_cast<uint32_t>(count));
        DataCopy(x2Local, gX2_[offset], static_cast<uint32_t>(count));
    } else {
        const DataCopyExtParams ext{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{
            true, 0, static_cast<uint8_t>(perDma - count % perDma), static_cast<T>(0)};
        DataCopyPad(x1Local, gX1_[offset], ext, pad);
        DataCopyPad(x2Local, gX2_[offset], ext, pad);
    }
    queX1_.EnQue(x1Local);
    queX2_.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqualKernel<T>::CalcTile(int64_t count)
{
    LocalTensor<T> x1Local = queX1_.DeQue<T>();
    LocalTensor<T> x2Local = queX2_.DeQue<T>();
    LocalTensor<uint8_t> yLocal = queY_.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> mask = bufMask_.Get<uint8_t>();
    LocalTensor<uint8_t> valueFalse = bufFalse_.Get<uint8_t>();
    LocalTensor<uint8_t> valueTrue = bufTrue_.Get<uint8_t>();

    // 0 / 1 两个候选值只与掩码有关，按 tile 长度填充
    Duplicate<uint8_t>(valueFalse, static_cast<uint8_t>(0), static_cast<int32_t>(count));
    Duplicate<uint8_t>(valueTrue, static_cast<uint8_t>(1), static_cast<int32_t>(count));

    // 掩码: x2 < x1 => 该位置应为 0
    Compare(mask, x2Local, x1Local, CMPMODE::LT, static_cast<uint32_t>(count));

    // Select: 掩码位为 1 取 valueFalse，否则取 valueTrue，即 (x1 <= x2) ? 1 : 0
    Select(yLocal, mask, valueFalse, valueTrue, SELMODE::VSEL_TENSOR_TENSOR_MODE,
           static_cast<uint32_t>(count));

    queY_.EnQue(yLocal);
    queX1_.FreeTensor(x1Local);
    queX2_.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqualKernel<T>::StoreTile(int64_t offset, int64_t count)
{
    LocalTensor<uint8_t> yLocal = queY_.DeQue<uint8_t>();
    if (count % DMA_UNIT == 0) {
        DataCopy(gY_[offset], yLocal, static_cast<uint32_t>(count));
    } else {
        const DataCopyExtParams ext{1, static_cast<uint32_t>(count), 0, 0, 0};
        DataCopyPad(gY_[offset], yLocal, ext);
    }
    queY_.FreeTensor(yLocal);
}

} // namespace NsLessEqual

#endif // LESSEQUAL_H
