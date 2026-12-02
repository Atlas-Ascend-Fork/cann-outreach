#ifndef LEAKYRELU_H
#define LEAKYRELU_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
namespace NsLeakyrelu {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t TILE_LENGTH = 256;
template <typename T> class Leakyrelu {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tiling)
    {
        slope_ = static_cast<T>(tiling->negativeSlope);
        tileNum_ = tiling->tileNum;
        const int64_t blockLength = static_cast<int64_t>(tileNum_) * TILE_LENGTH;
        const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * blockLength;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength);
        pipe_.InitBuffer(xQueue_, BUFFER_NUM, TILE_LENGTH * sizeof(T));
        pipe_.InitBuffer(yQueue_, BUFFER_NUM, TILE_LENGTH * sizeof(T));
        pipe_.InitBuffer(positive_, TILE_LENGTH * sizeof(T));
        pipe_.InitBuffer(negative_, TILE_LENGTH * sizeof(T));
    }
    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < tileNum_; ++i) {
            auto x = xQueue_.AllocTensor<T>();
            DataCopy(x, xGm_[i * TILE_LENGTH], TILE_LENGTH);
            xQueue_.EnQue(x);
            x = xQueue_.DeQue<T>();
            auto y = yQueue_.AllocTensor<T>();
            auto pos = positive_.Get<T>();
            auto neg = negative_.Get<T>();
            Maxs(pos, x, static_cast<T>(0), TILE_LENGTH);
            Mins(neg, x, static_cast<T>(0), TILE_LENGTH);
            Muls(neg, neg, slope_, TILE_LENGTH);
            Add(y, pos, neg, TILE_LENGTH);
            yQueue_.EnQue(y);
            xQueue_.FreeTensor(x);
            y = yQueue_.DeQue<T>();
            DataCopy(yGm_[i * TILE_LENGTH], y, TILE_LENGTH);
            yQueue_.FreeTensor(y);
        }
    }
private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue_;
    TBuf<QuePosition::VECCALC> positive_;
    TBuf<QuePosition::VECCALC> negative_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    T slope_;
    uint32_t tileNum_;
};
} // namespace NsLeakyrelu
#endif
