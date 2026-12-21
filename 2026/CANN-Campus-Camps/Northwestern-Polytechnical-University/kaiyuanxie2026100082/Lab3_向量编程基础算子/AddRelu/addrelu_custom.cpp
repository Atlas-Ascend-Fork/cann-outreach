#include "kernel_operator.h"

constexpr int32_t TOTAL_LENGTH = 8 * 2048;
constexpr int32_t USE_CORE_NUM = 8;
constexpr int32_t BLOCK_LENGTH = TOTAL_LENGTH / USE_CORE_NUM;
constexpr int32_t TILE_NUM = 8;
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t TILE_LENGTH = BLOCK_LENGTH / TILE_NUM / BUFFER_NUM;

class KernelAddRelu {
public:
    __aicore__ inline KernelAddRelu() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z)
    {
        // 每个 Block 独立处理 2048 个 float。
        const auto start = AscendC::GetBlockIdx() * BLOCK_LENGTH;
        xGm.SetGlobalBuffer((__gm__ float *)x + start, BLOCK_LENGTH);
        yGm.SetGlobalBuffer((__gm__ float *)y + start, BLOCK_LENGTH);
        zGm.SetGlobalBuffer((__gm__ float *)z + start, BLOCK_LENGTH);
        pipe.InitBuffer(qX, BUFFER_NUM, TILE_LENGTH * sizeof(float));
        pipe.InitBuffer(qY, BUFFER_NUM, TILE_LENGTH * sizeof(float));
        pipe.InitBuffer(qZ, BUFFER_NUM, TILE_LENGTH * sizeof(float));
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
        auto y = qY.AllocTensor<float>();
        AscendC::DataCopy(x, xGm[offset], TILE_LENGTH);
        AscendC::DataCopy(y, yGm[offset], TILE_LENGTH);
        qX.EnQue(x);
        qY.EnQue(y);
    }

    __aicore__ inline void Compute()
    {
        auto x = qX.DeQue<float>();
        auto y = qY.DeQue<float>();
        auto z = qZ.AllocTensor<float>();
        // 一次处理 128 个元素，计算 max(x + y, 0)。
        AscendC::AddRelu(z, x, y, TILE_LENGTH);
        qZ.EnQue(z);
        qX.FreeTensor(x);
        qY.FreeTensor(y);
    }

    __aicore__ inline void CopyOut(int32_t offset)
    {
        auto z = qZ.DeQue<float>();
        AscendC::DataCopy(zGm[offset], z, TILE_LENGTH);
        qZ.FreeTensor(z);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> qX, qY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> qZ;
    AscendC::GlobalTensor<float> xGm, yGm, zGm;
};

extern "C" __global__ __aicore__ void addrelu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    KernelAddRelu op;
    op.Init(x, y, z);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
void addrelu_custom_do(uint32_t blockDim, void *stream, uint8_t *x, uint8_t *y, uint8_t *z)
{
    addrelu_custom<<<blockDim, nullptr, stream>>>(x, y, z);
}
#endif
