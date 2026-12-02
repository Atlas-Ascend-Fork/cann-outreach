#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileLength)
    {
        this->tileLength = tileLength;
        // 单核场景：blockLength 即总长度
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = (this->blockLength + tileLength - 1) / tileLength;

        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * this->blockLength, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * this->blockLength, this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
        // float 中间缓存：x(浮点) / (1+x) / (1-x)
        pipe.InitBuffer(bufX, tileLength * sizeof(float));
        pipe.InitBuffer(bufNum, tileLength * sizeof(float));
        pipe.InitBuffer(bufDen, tileLength * sizeof(float));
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
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        uint32_t cnt = CalcCnt(progress);
        DataCopy(xLocal, xGm[progress * this->tileLength], cnt * sizeof(half));
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();

        LocalTensor<float> xF = bufX.Get<float>();
        LocalTensor<float> num = bufNum.Get<float>();
        LocalTensor<float> den = bufDen.Get<float>();
        uint32_t cnt = CalcCnt(progress);

        // half -> float，保证精度
        Cast(xF, xLocal, RoundMode::CAST_NONE, cnt);
        // num = 1 + x
        Adds(num, xF, 1.0f, cnt);
        // den = 1 - x
        Muls(den, xF, -1.0f, cnt);
        Adds(den, den, 1.0f, cnt);
        // (1+x)/(1-x)
        Div(num, num, den, cnt);
        // 0.5 * ln((1+x)/(1-x))
        Log(num, num, cnt);
        Muls(num, num, 0.5f, cnt);
        // float -> half
        Cast(yLocal, num, RoundMode::CAST_RINT, cnt);

        inQueueX.FreeTensor(xLocal);
        outQueueY.EnQue(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        uint32_t cnt = CalcCnt(progress);
        DataCopy(yGm[progress * this->tileLength], yLocal, cnt * sizeof(half));
        outQueueY.FreeTensor(yLocal);
    }

    // 最后一个 tile 处理剩余元素数
    __aicore__ inline uint32_t CalcCnt(int32_t progress)
    {
        uint32_t remain = this->blockLength - progress * this->tileLength;
        return remain < this->tileLength ? remain : this->tileLength;
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<TPosition::VECCALC> bufX;
    TBuf<TPosition::VECCALC> bufNum;
    TBuf<TPosition::VECCALC> bufDen;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    uint32_t blockLength = 0;
    uint32_t tileLength = 0;
    uint32_t tileNum = 0;
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileLength);
    op.Process();
}
