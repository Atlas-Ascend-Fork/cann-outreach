#include "kernel_operator.h"
#include "../op_host/atanh_tiling.h"

constexpr uint32_t BUFFER_NUM = 2;  // double buffer on VECIN / VECOUT queues
constexpr uint32_t ALIGN_NUM = 16;  // 32B / sizeof(half)

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t tileLength, uint32_t formerNum,
                                uint32_t formerLength, uint32_t tailLength, uint32_t formerTileNum,
                                uint32_t tailTileNum, uint32_t formerLastTileLength,
                                uint32_t tailLastTileLength)
    {
        this->tileLength = tileLength;
        const uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());

        uint32_t blockLength = 0;
        uint32_t offset = 0;
        if (blockIdx < formerNum) {
            blockLength = formerLength;
            offset = blockIdx * blockLength;
            this->tileNum = formerTileNum;
            this->lastTileLength = formerLastTileLength;
        } else {
            blockLength = tailLength;
            offset = formerNum * formerLength + (blockIdx - formerNum) * blockLength;
            this->tileNum = tailTileNum;
            this->lastTileLength = tailLastTileLength;
        }
        this->blockLength = blockLength;

        if (blockLength == 0U || this->tileLength == 0U) {
            this->tileNum = 0U;
            return;
        }

        xGm.SetGlobalBuffer((__gm__ half *)x + offset, blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + offset, blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        // fp32 scratch for (1+x), (1-x) and ln((1+x)/(1-x))
        pipe.InitBuffer(tmpBuf0, this->tileLength * sizeof(float));
        pipe.InitBuffer(tmpBuf1, this->tileLength * sizeof(float));
        pipe.InitBuffer(tmpBuf2, this->tileLength * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->tileNum; ++i) {
            const uint32_t curLen = (i == this->tileNum - 1U) ? this->lastTileLength : this->tileLength;
            const uint32_t offset = i * this->tileLength;
            CopyIn(offset, curLen);
            Compute(curLen);
            CopyOut(offset, curLen);
        }
    }

private:
    __aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align)
    {
        if (align == 0U) {
            return value;
        }
        return (value + align - 1U) / align * align;
    }

    __aicore__ inline void CopyIn(uint32_t offset, uint32_t curLen)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        const uint32_t alignedLen = AlignUp(curLen, ALIGN_NUM);
        const uint8_t rightPad = static_cast<uint8_t>(alignedLen - curLen);
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<half> padParams{true, 0, rightPad, 0};
        AscendC::DataCopyPad(xLocal, xGm[offset], copyParams, padParams);
        inQueueX.EnQue(xLocal);
    }

    // y = 0.5 * ln((1+x)/(1-x)), computed in fp32 then rounded back to fp16.
    // Domain: x in (-1, 1). |x| == 1 yields +/-inf; |x| > 1 yields NaN (ln of a negative).
    __aicore__ inline void Compute(uint32_t curLen)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        AscendC::LocalTensor<float> xFp32 = tmpBuf0.Get<float>();
        AscendC::LocalTensor<float> onePlus = tmpBuf1.Get<float>();
        AscendC::LocalTensor<float> oneMinus = tmpBuf2.Get<float>();

        const int32_t calcLen = static_cast<int32_t>(AlignUp(curLen, ALIGN_NUM));

        AscendC::Cast(xFp32, xLocal, AscendC::RoundMode::CAST_NONE, calcLen);
        AscendC::Adds(onePlus, xFp32, static_cast<float>(1.0f), calcLen);
        AscendC::Muls(oneMinus, xFp32, static_cast<float>(-1.0f), calcLen);
        AscendC::Adds(oneMinus, oneMinus, static_cast<float>(1.0f), calcLen);
        AscendC::Div(onePlus, onePlus, oneMinus, calcLen);
        AscendC::Ln(onePlus, onePlus, calcLen);
        AscendC::Muls(onePlus, onePlus, static_cast<float>(0.5f), calcLen);
        AscendC::Cast(yLocal, onePlus, AscendC::RoundMode::CAST_RINT, calcLen);

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t curLen)
    {
        AscendC::LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPad(yGm[offset], yLocal, copyParams);
        outQueueY.FreeTensor(yLocal);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf2;
    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> yGm;
    uint32_t tileLength = 0;
    uint32_t tileNum = 0;
    uint32_t lastTileLength = 0;
    uint32_t blockLength = 0;
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.get_tileLength(), tilingData.get_formerNum(),
            tilingData.get_formerLength(), tilingData.get_tailLength(),
            tilingData.get_formerTileNum(), tilingData.get_tailTileNum(),
            tilingData.get_formerLastTileLength(), tilingData.get_tailLastTileLength());
    op.Process();
}
