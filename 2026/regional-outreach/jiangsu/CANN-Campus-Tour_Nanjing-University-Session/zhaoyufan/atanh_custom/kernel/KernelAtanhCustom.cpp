#include "../atanh_custom_tiling.h"
#include "kernel_operator.h"

constexpr int BUFFER_NUM = 2;

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, uint32_t totalLength) {
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = this->blockLength / TILE_NUM;
        xGm.SetGlobalBuffer((__gm__ half*)x + GetBlockIdx() * this->blockLength, this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half*)z + GetBlockIdx() * this->blockLength, this->blockLength);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_NUM * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_NUM * sizeof(half));
    }

    __aicore__ inline void Process() {
        int loopCount = this->tileNum;
        for (int i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress) {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * TILE_NUM], TILE_NUM);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress) {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        // 反双曲正切：z = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
        Atanh(zLocal, xLocal, TILE_NUM);
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress) {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * TILE_NUM], zLocal, TILE_NUM);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    static constexpr int TILE_NUM = 4096;
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, zGm;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
};

extern "C" __global__ __aicore__ void atanh_custom(GM_ADDR x, GM_ADDR z, GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, z, tilingData.totalLength);
    op.Process();
}
