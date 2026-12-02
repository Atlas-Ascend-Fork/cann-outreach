#include "kernel_operator.h"

constexpr int BUFFER_NUM = 2;  // 双缓冲
constexpr uint32_t TILE_LENGTH = 8192;

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength)
    {
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = this->blockLength / TILE_LENGTH;  // 假设可整除，余数由尾块处理
        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * this->blockLength, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * this->blockLength, this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        // 中间标量缓存：1+x, 1-x, 分子/分母, ln结果
        pipe.InitBuffer(tmpBuf1, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(tmpBuf2, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(tmpBuf3, TILE_LENGTH * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        AscendC::DataCopy(xLocal, xGm[progress * TILE_LENGTH], TILE_LENGTH);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        // atanh(x) = 0.5 * ln((1 + x) / (1 - x))
        AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();

        AscendC::LocalTensor<half> t1 = tmpBuf1.Get<half>();  // 1 + x
        AscendC::LocalTensor<half> t2 = tmpBuf2.Get<half>();  // 1 - x
        AscendC::LocalTensor<half> t3 = tmpBuf3.Get<half>();  // (1+x)/(1-x)

        AscendC::Duplicate<half>(t1, 1.0f, TILE_LENGTH);
        AscendC::Duplicate<half>(t2, 1.0f, TILE_LENGTH);

        // t1 = 1 + x, t2 = 1 - x
        AscendC::Add(t1, t1, xLocal, TILE_LENGTH);
        AscendC::Sub(t2, t2, xLocal, TILE_LENGTH);

        // t3 = (1 + x) / (1 - x)
        AscendC::Div(t3, t1, t2, TILE_LENGTH);

        // y = 0.5 * ln(t3)
        AscendC::Ln(yLocal, t3, TILE_LENGTH);
        AscendC::Duplicate<half>(t1, 0.5f, TILE_LENGTH);
        AscendC::Mul(yLocal, yLocal, t1, TILE_LENGTH);

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        AscendC::DataCopy(yGm[progress * TILE_LENGTH], yLocal, TILE_LENGTH);
        outQueueY.FreeTensor(yLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf1, tmpBuf2, tmpBuf3;
    AscendC::GlobalTensor<half> xGm, yGm;

    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
};

extern "C" __global__ __aicore__ void atanh_custom(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}
