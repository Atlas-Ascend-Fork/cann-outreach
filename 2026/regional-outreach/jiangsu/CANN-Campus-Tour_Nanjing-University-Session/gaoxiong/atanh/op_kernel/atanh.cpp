#include "kernel_operator.h"

#include "atanh_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t BUFFER_NUM = 2;
}

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AtanhTilingData &tilingData)
    {
        totalLength_ = tilingData.totalLength;
        tileLength_ = tilingData.tileLength;
        tileNum_ = tilingData.tileNum;
        tilesPerCore_ = tilingData.tilesPerCore;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), totalLength_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), totalLength_);

        pipe_.InitBuffer(inQueue_, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueue_, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe_.InitBuffer(srcFp32Buf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(dstFp32Buf_, tileLength_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const uint32_t startTile = GetBlockIdx() * tilesPerCore_;
        for (uint32_t i = 0; i < tilesPerCore_; ++i) {
            const uint32_t tileIdx = startTile + i;
            if (tileIdx >= tileNum_) {
                break;
            }
            const uint32_t offset = tileIdx * tileLength_;
            const uint32_t remain = totalLength_ - offset;
            const uint32_t curLength = (remain < tileLength_) ? remain : tileLength_;
            CopyIn(offset, curLength);
            Compute(curLength);
            CopyOut(offset, curLength);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t curLength)
    {
        LocalTensor<half> xLocal = inQueue_.AllocTensor<half>();
        DataCopy(xLocal, xGm_[offset], curLength);
        inQueue_.EnQue<half>(xLocal);
    }

    __aicore__ inline void Compute(uint32_t curLength)
    {
        LocalTensor<half> xLocal = inQueue_.DeQue<half>();
        LocalTensor<half> yLocal = outQueue_.AllocTensor<half>();
        LocalTensor<float> srcFp32 = srcFp32Buf_.Get<float>();
        LocalTensor<float> dstFp32 = dstFp32Buf_.Get<float>();

        // fp16 输入先升到 fp32，避免小值区间 atanh(x) ~ x 时丢精度
        Cast(srcFp32, xLocal, RoundMode::CAST_NONE, curLength);
        PipeBarrier<PIPE_V>();
        Atanh(dstFp32, srcFp32, curLength);
        PipeBarrier<PIPE_V>();
        Cast(yLocal, dstFp32, RoundMode::CAST_NONE, curLength);

        inQueue_.FreeTensor(xLocal);
        outQueue_.EnQue<half>(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t curLength)
    {
        LocalTensor<half> yLocal = outQueue_.DeQue<half>();
        DataCopy(yGm_[offset], yLocal, curLength);
        outQueue_.FreeTensor(yLocal);
    }

    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueue_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueue_;
    TBuf<TPosition::VECCALC> srcFp32Buf_;
    TBuf<TPosition::VECCALC> dstFp32Buf_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;
    uint32_t totalLength_ = 0;
    uint32_t tileLength_ = 0;
    uint32_t tileNum_ = 0;
    uint32_t tilesPerCore_ = 0;
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(AtanhTilingData, tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData);
    op.Process();
}
