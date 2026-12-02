#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // double buffer

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, uint32_t totalLength)
    {
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = this->blockLength / TILE_LENGTH;
        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->blockLength * GetBlockIdx(), this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        // float 精度中间结果缓冲
        pipe.InitBuffer(bufX, TILE_LENGTH * sizeof(float));
        pipe.InitBuffer(bufT1, TILE_LENGTH * sizeof(float));
        pipe.InitBuffer(bufT2, TILE_LENGTH * sizeof(float));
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
        DataCopy(xLocal, xGm[progress * TILE_LENGTH], TILE_LENGTH);
        inQueueX.EnQue(xLocal);
    }

    // atanh(x) = 0.5 * ln((1 + x) / (1 - x))
    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        LocalTensor<float> xFloat = bufX.Get<float>();
        LocalTensor<float> t1 = bufT1.Get<float>();
        LocalTensor<float> t2 = bufT2.Get<float>();

        // half -> float 提升精度
        Cast(xFloat, xLocal, RoundMode::CAST_NONE, TILE_LENGTH);
        // 1 + x
        Adds(t1, xFloat, 1.0f, TILE_LENGTH);
        // 1 - x
        Muls(t2, xFloat, -1.0f, TILE_LENGTH);
        Adds(t2, t2, 1.0f, TILE_LENGTH);
        // (1 + x) / (1 - x)
        Div(t1, t1, t2, TILE_LENGTH);
        // ln(...)
        Ln(t1, t1, TILE_LENGTH);
        // 0.5 * ln(...)
        Muls(t1, t1, 0.5f, TILE_LENGTH);
        // float -> half
        Cast(zLocal, t1, RoundMode::CAST_ROUND, TILE_LENGTH);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * TILE_LENGTH], zLocal, TILE_LENGTH);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    static constexpr int TILE_LENGTH = 128; // 每次搬运/计算的元素个数
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    TBuf<TPosition::VECCALC> bufX, bufT1, bufT2;
    GlobalTensor<half> xGm, zGm;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, z, tilingData.totalLength);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}
