#include "kernel_operator.h"

class KernelAddCustom {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileLength) {
        totalLength_ = totalLength;
        tileLength_ = tileLength;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), totalLength);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), totalLength);
        zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z), totalLength);
        pipe_.InitBuffer(xQueue_, 1, tileLength * sizeof(half));
        pipe_.InitBuffer(yQueue_, 1, tileLength * sizeof(half));
        pipe_.InitBuffer(zQueue_, 1, tileLength * sizeof(half));
    }
    __aicore__ inline void Process() {
        for (uint32_t offset = 0; offset < totalLength_; offset += tileLength_) {
            const uint32_t count = (totalLength_ - offset < tileLength_)
                ? totalLength_ - offset : tileLength_;
            auto x = xQueue_.AllocTensor<half>();
            auto y = yQueue_.AllocTensor<half>();
            AscendC::DataCopy(x, xGm_[offset], count);
            AscendC::DataCopy(y, yGm_[offset], count);
            xQueue_.EnQue(x);
            yQueue_.EnQue(y);
            x = xQueue_.DeQue<half>();
            y = yQueue_.DeQue<half>();
            auto z = zQueue_.AllocTensor<half>();
            AscendC::Add(z, x, y, count);
            zQueue_.EnQue(z);
            xQueue_.FreeTensor(x);
            yQueue_.FreeTensor(y);
            z = zQueue_.DeQue<half>();
            AscendC::DataCopy(zGm_[offset], z, count);
            zQueue_.FreeTensor(z);
        }
    }
private:
    uint32_t totalLength_, tileLength_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> xQueue_, yQueue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> zQueue_;
    AscendC::GlobalTensor<half> xGm_, yGm_, zGm_;
};

extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KernelAddCustom kernel;
    kernel.Init(x, y, z, tilingData.totalLength, tilingData.tileLength);
    kernel.Process();
}
