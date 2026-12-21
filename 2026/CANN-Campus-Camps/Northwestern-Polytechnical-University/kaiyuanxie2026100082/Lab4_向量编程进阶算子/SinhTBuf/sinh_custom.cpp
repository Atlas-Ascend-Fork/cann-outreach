#include "kernel_operator.h"

constexpr int32_t TOTAL_LENGTH = 8 * 2048;
constexpr int32_t USE_CORE_NUM = 8;
constexpr int32_t BLOCK_LENGTH = TOTAL_LENGTH / USE_CORE_NUM;
constexpr int32_t TILE_NUM = 8;
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t TILE_LENGTH = BLOCK_LENGTH / TILE_NUM / BUFFER_NUM;

class KernelSinhTBuf {
public:
    __aicore__ inline KernelSinhTBuf() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z)
    {
        const auto start = AscendC::GetBlockIdx() * BLOCK_LENGTH;
        xGm.SetGlobalBuffer((__gm__ float *)x + start, BLOCK_LENGTH);
        zGm.SetGlobalBuffer((__gm__ float *)z + start, BLOCK_LENGTH);
        pipe.InitBuffer(qX, BUFFER_NUM, TILE_LENGTH * sizeof(float));
        pipe.InitBuffer(qZ, BUFFER_NUM, TILE_LENGTH * sizeof(float));
        // 每个核分配一块临时空间，供各轮向量计算复用。
        pipe.InitBuffer(tmpBuf, TILE_LENGTH * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < TILE_NUM * BUFFER_NUM; ++i) {
            CopyIn(i * TILE_LENGTH);
            Compute();
            CopyOut(i * TILE_LENGTH);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t offset)
    {
        auto x = qX.AllocTensor<float>();
        AscendC::DataCopy(x, xGm[offset], TILE_LENGTH);
        qX.EnQue(x);
    }

    __aicore__ inline void Compute()
    {
        auto x = qX.DeQue<float>();
        auto z = qZ.AllocTensor<float>();
        auto neg = tmpBuf.Get<float>();
        // sinh(x) = (exp(x) - exp(-x)) / 2，输入 x 保持不变。
        AscendC::Exp(z, x, TILE_LENGTH);
        AscendC::Muls(neg, x, -1.0f, TILE_LENGTH);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(neg, neg, TILE_LENGTH);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(z, z, neg, TILE_LENGTH);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(z, z, 0.5f, TILE_LENGTH);
        qZ.EnQue(z);
        qX.FreeTensor(x);
    }

    __aicore__ inline void CopyOut(int32_t offset)
    {
        auto z = qZ.DeQue<float>();
        AscendC::DataCopy(zGm[offset], z, TILE_LENGTH);
        qZ.FreeTensor(z);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> qX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> qZ;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
    AscendC::GlobalTensor<float> xGm, zGm;
};

extern "C" __global__ __aicore__ void sinhtbuf_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    (void)y;
    KernelSinhTBuf op;
    op.Init(x, z);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
void sinhtbuf_custom_do(uint32_t blockDim, void *stream, uint8_t *x, uint8_t *y, uint8_t *z)
{
    sinhtbuf_custom<<<blockDim, nullptr, stream>>>(x, y, z);
}
#endif
