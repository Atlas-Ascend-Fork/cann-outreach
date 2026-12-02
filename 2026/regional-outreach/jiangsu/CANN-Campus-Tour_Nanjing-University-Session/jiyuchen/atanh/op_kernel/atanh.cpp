// op_kernel/atanh.cpp : 设备侧 Ascend C 算子实现
// 功能: z = atanh(x) (逐元素反双曲正切), float16, 4D [N4, N3, N2, N1], ND 格式
#include "kernel_operator.h"
#include "atanh_tiling.h"

using namespace AscendC;

constexpr int BUFFER_NUM = 2; // 双缓冲, 计算与搬运重叠

// 每个 Core 内部执行的算子逻辑: CopyIn -> Compute -> CopyOut
class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, AtanhTilingData &tiling)
    {
        this->totalLength = tiling.totalLength;
        this->tileNum = tiling.tileNum;
        this->blockLength = this->totalLength / GetBlockNum();
        this->tileLength = this->blockLength / this->tileNum
                           + (this->blockLength % this->tileNum != 0);

        xGm.SetGlobalBuffer((__gm__ half*)x + this->blockLength * GetBlockIdx(),
                            this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half*)z + this->blockLength * GetBlockIdx(),
                            this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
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
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        // 高精度矢量接口: z = atanh(x), 定义域 (-1, 1)
        Atanh(zLocal, xLocal, this->tileLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, zGm;
    uint32_t totalLength = 0;
    uint32_t blockLength = 0; // 每个 core 处理的元素数
    uint32_t tileNum = 0;     // 分块次数
    uint32_t tileLength = 0;  // 每块元素数
};

// 供框架调用的核函数入口, tiling 数据由框架下发
extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR z, GM_ADDR tilingGm)
{
    GET_TILING_DATA(tiling, tilingGm);
    KernelAtanh op;
    op.Init(x, z, tiling);
    op.Process();
}
