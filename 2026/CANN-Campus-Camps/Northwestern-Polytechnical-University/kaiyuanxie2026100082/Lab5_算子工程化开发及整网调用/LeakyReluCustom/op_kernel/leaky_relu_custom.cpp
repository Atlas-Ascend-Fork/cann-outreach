#include "kernel_operator.h"
#include "leaky_relu_custom_tiling.h"

class KernelLeakyRelu {
public:
    __aicore__ inline KernelLeakyRelu() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t block, uint32_t tile, float slope)
    {
        const uint32_t start = AscendC::GetBlockIdx() * block;
        xGm.SetGlobalBuffer((__gm__ float *)x + start, block);
        yGm.SetGlobalBuffer((__gm__ float *)y + start, block);
        tileLength = tile;
        rounds = block / tile;
        a = slope;
        pipe.InitBuffer(qX, 2, tile * sizeof(float));
        pipe.InitBuffer(qY, 2, tile * sizeof(float));
        pipe.InitBuffer(tmp, tile * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < rounds; ++i) {
            const uint32_t offset = i * tileLength;
            auto src = qX.AllocTensor<float>();
            AscendC::DataCopy(src, xGm[offset], tileLength);
            qX.EnQue(src);
            Compute();
            auto dst = qY.DeQue<float>();
            AscendC::DataCopy(yGm[offset], dst, tileLength);
            qY.FreeTensor(dst);
        }
    }

private:
    __aicore__ inline void Compute()
    {
        auto x = qX.DeQue<float>();
        auto y = qY.AllocTensor<float>();
        auto neg = tmp.Get<float>();
        // y = max(x, 0) + a * min(x, 0)，不限制 a 的正负。
        AscendC::Maxs(y, x, 0.0f, tileLength);
        AscendC::Mins(neg, x, 0.0f, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(neg, neg, a, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(y, y, neg, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        qY.EnQue(y);
        qX.FreeTensor(x);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> qX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> qY;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp;
    AscendC::GlobalTensor<float> xGm, yGm;
    uint32_t tileLength, rounds;
    float a;
};

extern "C" __global__ __aicore__ void leaky_relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LeakyReluCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);
    KernelLeakyRelu op;
    op.Init(x, y, tilingData.blockLength, tilingData.tileLength, tilingData.a);
    op.Process();
}
