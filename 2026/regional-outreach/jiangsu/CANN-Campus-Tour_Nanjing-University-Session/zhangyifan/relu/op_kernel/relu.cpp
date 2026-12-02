/**
 * Relu 算子核函数（AscendC 框架）
 * 输入：1 个 float16 张量，4 维 [N4, N3, N2, N1]，ND 格式
 * 输出：1 个 float16 张量，shape 与输入相同
 * 计算：y = max(x, 0)
 */
#include "kernel_operator.h"
#include "relu_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 双 buffer，流水并行

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData *tiling)
    {
        this->totalNum = tiling->totalNum;
        this->tileNum = tiling->tileNum;
        this->tileLength = tiling->tileLength;
        this->lastTail = tiling->lastTail;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), this->totalNum);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), this->totalNum);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < this->tileNum; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline uint32_t GetTileLen(int32_t idx) const
    {
        return (idx == this->tileNum - 1) ? this->lastTail : this->tileLength;
    }

    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * this->tileLength], GetTileLen(progress));
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        const uint32_t tileLen = GetTileLen(progress);

        // Relu: y = max(x, 0)
        Maxs(yLocal, xLocal, static_cast<half>(0), tileLen);

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm[progress * this->tileLength], yLocal, GetTileLen(progress));
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t totalNum = 0;
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
    uint32_t lastTail = 0;
};

extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelRelu op;
    op.Init(x, y, &tilingData);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}
