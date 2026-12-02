/*
 * Relu 算子 Kernel 侧实现 (AscendC)
 * y = max(x, 0), float16, 4维 ND
 */
#include "kernel_operator.h"
#include "relu_tiling.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;  // 双缓冲

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, ReluTilingData tilingData)
    {
        this->dataTotal = tilingData.dataTotal;
        this->formerNum = tilingData.formerNum;
        this->tailNum = tilingData.tailNum;
        this->formerLength = tilingData.formerLength;
        this->tailLength = tilingData.tailLength;

        // 大块在前, 尾块在后的偏移计算
        if (GetBlockIdx() < this->formerNum) {
            this->tileLength = this->formerLength;
            this->blockOffset = this->formerLength * GetBlockIdx();
        } else {
            this->tileLength = this->tailLength;
            this->blockOffset = this->formerLength * this->formerNum;
        }
        xGm.SetGlobalBuffer((__gm__ half*)x + this->blockOffset, this->tileLength);
        yGm.SetGlobalBuffer((__gm__ half*)y + this->blockOffset, this->tileLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (this->tileLength == 0) {
            return;
        }
        CopyIn();
        Compute();
        CopyOut();
    }

private:
    __aicore__ inline void CopyIn()
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm, this->tileLength);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        // y = max(x, 0)
        Maxs(yLocal, xLocal, static_cast<half>(0.0f), this->tileLength);
        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut()
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm, yLocal, this->tileLength);
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t dataTotal = 0;
    uint32_t tileLength = 0;
    uint32_t blockOffset = 0;
    uint32_t formerNum = 0;
    uint32_t tailNum = 0;
    uint32_t formerLength = 0;
    uint32_t tailLength = 0;
};

extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    ReluTilingData tilingData;
    if (GetSysWorkSpacePtr() == nullptr) {
        return;
    }
    TPipe pipe;
    __gm__ uint8_t* tilingPtr = (__gm__ uint8_t*)tiling;
    // 反序列化 tiling 数据
    ReluTilingData* p = &tilingData;
    uint32_t* src = reinterpret_cast<uint32_t*>(tilingPtr);
    uint32_t* dst = reinterpret_cast<uint32_t*>(p);
    for (int i = 0; i < static_cast<int>(sizeof(ReluTilingData) / sizeof(uint32_t)); i++) {
        dst[i] = src[i];
    }
    KernelRelu op;
    op.Init(x, y, tilingData);
    op.Process();
}
