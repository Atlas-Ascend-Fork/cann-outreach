/*!
 * \file less_equal.h
 * \brief LessEqual kernel 实现（y = x1 <= x2，输出 bool）
 *
 * 数据通路：
 *   CopyIn(x1, x2) -> Compare(LE) 得到位掩码 -> Select 用 1/0 覆盖掩码 -> CopyOut(uint8)
 *
 * 说明：输出的 bool 在内存中占 1 字节，因此输出队列、GM 切分都按 uint8_t 处理，
 *       与输入的 float32/float16 解耦。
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
constexpr int64_t CMP_ALIGN = 256;   // Compare / Select 的元素对齐粒度
constexpr int64_t DMA_ALIGN = 32;    // 32B DMA 粒度

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t count);
    __aicore__ inline void Compute(int64_t count);
    __aicore__ inline void CopyOut(int64_t offset, int64_t count);

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueX1_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueX2_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueY_;
    TBuf<QuePosition::VECCALC> maskBuf_;
    TBuf<QuePosition::VECCALC> zeroBuf_;
    TBuf<QuePosition::VECCALC> oneBuf_;

    GlobalTensor<T> gmX1_;
    GlobalTensor<T> gmX2_;
    GlobalTensor<uint8_t> gmY_;

    int64_t coreElems_ = 0;
    int64_t tileElems_ = 0;
    int64_t tileCount_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                          const LessEqualTilingData* tiling)
{
    const int64_t totalNum = tiling->totalNum;
    const int64_t blockFactor = tiling->blockFactor;
    const int64_t coreOffset = static_cast<int64_t>(GetBlockIdx()) * blockFactor;

    coreElems_ = blockFactor;
    if (coreOffset + coreElems_ > totalNum) {
        coreElems_ = totalNum - coreOffset;
    }
    if (coreElems_ <= 0) {
        coreElems_ = 0;
        tileElems_ = 0;
        tileCount_ = 0;
        return;
    }

    tileElems_ = tiling->ubFactor;
    if (tileElems_ > coreElems_) {
        tileElems_ = coreElems_;
    }
    tileCount_ = (coreElems_ + tileElems_ - 1) / tileElems_;

    gmX1_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + coreOffset, coreElems_);
    gmX2_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + coreOffset, coreElems_);
    gmY_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + coreOffset, coreElems_);

    // 与 host 侧 ubFactor 预算使用同一口径：2 路输入 + 1 路输出 + 掩码 + 真值/假值向量。
    const int64_t alignedTile = (tiling->ubFactor > 0) ? tiling->ubFactor : 1;
    const int64_t bufferElems = (alignedTile + CMP_ALIGN - 1) / CMP_ALIGN * CMP_ALIGN;
    const uint8_t depth = (coreElems_ <= tileElems_) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(BUFFER_NUM);

    pipe_.InitBuffer(inQueX1_, depth, static_cast<uint32_t>(bufferElems * sizeof(T)));
    pipe_.InitBuffer(inQueX2_, depth, static_cast<uint32_t>(bufferElems * sizeof(T)));
    pipe_.InitBuffer(outQueY_, depth, static_cast<uint32_t>(bufferElems * sizeof(uint8_t)));
    pipe_.InitBuffer(maskBuf_, static_cast<uint32_t>(bufferElems));
    pipe_.InitBuffer(zeroBuf_, static_cast<uint32_t>(bufferElems));
    pipe_.InitBuffer(oneBuf_, static_cast<uint32_t>(bufferElems));
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (coreElems_ <= 0 || tileCount_ <= 0) {
        return;
    }
    for (int64_t tile = 0; tile < tileCount_; ++tile) {
        const int64_t offset = tile * tileElems_;
        int64_t count = coreElems_ - offset;
        if (count > tileElems_) {
            count = tileElems_;
        }
        if (count <= 0) {
            break;
        }
        CopyIn(offset, count);
        Compute((count + CMP_ALIGN - 1) / CMP_ALIGN * CMP_ALIGN);
        CopyOut(offset, count);
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t offset, int64_t count)
{
    LocalTensor<T> x1Local = inQueX1_.AllocTensor<T>();
    LocalTensor<T> x2Local = inQueX2_.AllocTensor<T>();
    const int64_t dmaElems = DMA_ALIGN / static_cast<int64_t>(sizeof(T));

    if (count % dmaElems == 0) {
        DataCopy(x1Local, gmX1_[offset], static_cast<uint32_t>(count));
        DataCopy(x2Local, gmX2_[offset], static_cast<uint32_t>(count));
    } else {
        // 尾块不足一个 DMA 粒度，用 DataCopyPad 补齐，避免多读 GM
        const DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{
            true, 0, static_cast<uint8_t>(dmaElems - count % dmaElems), static_cast<T>(0)};
        DataCopyPad(x1Local, gmX1_[offset], params, pad);
        DataCopyPad(x2Local, gmX2_[offset], params, pad);
    }
    inQueX1_.EnQue(x1Local);
    inQueX2_.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t count)
{
    LocalTensor<T> x1Local = inQueX1_.DeQue<T>();
    LocalTensor<T> x2Local = inQueX2_.DeQue<T>();
    LocalTensor<uint8_t> yLocal = outQueY_.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> maskLocal = maskBuf_.Get<uint8_t>();
    LocalTensor<uint8_t> zeroLocal = zeroBuf_.Get<uint8_t>();
    LocalTensor<uint8_t> oneLocal = oneBuf_.Get<uint8_t>();

    // 真/假值向量各填一次；掩码为 1 的位置取 1，否则取 0
    Duplicate<uint8_t>(oneLocal, static_cast<uint8_t>(1), static_cast<int32_t>(count));
    Duplicate<uint8_t>(zeroLocal, static_cast<uint8_t>(0), static_cast<int32_t>(count));
    Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, static_cast<uint32_t>(count));
    Select(yLocal, maskLocal, oneLocal, zeroLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE,
           static_cast<uint32_t>(count));

    outQueY_.EnQue(yLocal);
    inQueX1_.FreeTensor(x1Local);
    inQueX2_.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t offset, int64_t count)
{
    LocalTensor<uint8_t> yLocal = outQueY_.DeQue<uint8_t>();
    if (count % DMA_ALIGN == 0) {
        DataCopy(gmY_[offset], yLocal, static_cast<uint32_t>(count));
    } else {
        const DataCopyExtParams params{1, static_cast<uint32_t>(count), 0, 0, 0};
        DataCopyPad(gmY_[offset], yLocal, params);
    }
    outQueY_.FreeTensor(yLocal);
}

} // namespace NsLessEqual

#endif // LESSEQUAL_H
