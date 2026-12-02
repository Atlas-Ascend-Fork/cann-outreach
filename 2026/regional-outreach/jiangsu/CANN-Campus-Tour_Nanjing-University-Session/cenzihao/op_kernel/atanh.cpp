#include "kernel_operator.h"
#include "../op_host/atanh_tiling.h"

namespace {
constexpr uint32_t kMaxTileLength = 128;
}

class KernelAtanh {
public:
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                uint64_t totalLength, uint32_t tileLength,
                                uint32_t tmpBufferBytes)
    {
        totalLength_ = totalLength;
        tileLength_ = tileLength;
        const uint64_t tilesPerBlock = (totalLength_ + tileLength_ * AscendC::GetBlockNum() - 1) /
                                       (tileLength_ * AscendC::GetBlockNum());
        blockStart_ = static_cast<uint64_t>(AscendC::GetBlockIdx()) * tilesPerBlock * tileLength_;
        blockLength_ = blockStart_ >= totalLength_ ? 0 :
            ((totalLength_ - blockStart_) < tilesPerBlock * tileLength_ ?
             (totalLength_ - blockStart_) : tilesPerBlock * tileLength_);
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), totalLength_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), totalLength_);
        pipe_.InitBuffer(xBuf_, kMaxTileLength * sizeof(half));
        pipe_.InitBuffer(yBuf_, kMaxTileLength * sizeof(half));
        pipe_.InitBuffer(tmpBuf_, tmpBufferBytes);
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ == 0) {
            return;
        }
        AscendC::LocalTensor<half> xLocal = xBuf_.Get<half>();
        AscendC::LocalTensor<half> yLocal = yBuf_.Get<half>();
        AscendC::LocalTensor<uint8_t> tmpLocal = tmpBuf_.Get<uint8_t>();
        uint64_t offset = blockStart_;
        const uint64_t end = blockStart_ + blockLength_;
        while (offset < end) {
            const uint32_t count = static_cast<uint32_t>((end - offset) < tileLength_ ? (end - offset) : tileLength_);
            AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(half)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<half> padParams{true, 0, 0, 0};
            AscendC::DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Atanh<half, false>(yLocal, xLocal, tmpLocal, count);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(yGm_[offset], yLocal, copyParams);
            offset += count;
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xBuf_, yBuf_, tmpBuf_;
    AscendC::GlobalTensor<half> xGm_;
    AscendC::GlobalTensor<half> yGm_;
    uint64_t totalLength_{0}, blockStart_{0}, blockLength_{0};
    uint32_t tileLength_{kMaxTileLength};
};

extern "C" __global__ __aicore__ void atanh(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                              __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    REGISTER_TILING_DEFAULT(AtanhTilingData);
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileLength, tilingData.tmpBufferBytes);
    op.Process();
}
