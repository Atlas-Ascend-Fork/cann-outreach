#include "kernel_operator.h"

#include "../op_host/inplace_rsqrt_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 双缓冲

class KernelInplaceRsqrt {
public:
    __aicore__ inline KernelInplaceRsqrt() {}

    __aicore__ inline void Init(__gm__ uint8_t* self, uint32_t totalLength, uint32_t tileNum)
    {
        this->tileNum = tileNum;
        // 按 Vector 核数均分数据，最后一核可能不满 blockLength
        this->blockLength = (totalLength + GetBlockNum() - 1) / GetBlockNum();
        uint32_t startIdx = GetBlockIdx() * this->blockLength;
        this->realBlockLength =
            (startIdx + this->blockLength <= totalLength) ?
            this->blockLength : (totalLength > startIdx ? totalLength - startIdx : 0);

        // 原位算子：读和写使用同一块 GM 内存
        this->selfGm.SetGlobalBuffer((__gm__ half*)self + startIdx, this->realBlockLength);

        pipe.InitBuffer(inQueue, BUFFER_NUM, tileNum * sizeof(half));
        pipe.InitBuffer(outQueue, BUFFER_NUM, tileNum * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (realBlockLength == 0) {
            return;
        }
        // 整块：tileNum 对齐的部分
        uint32_t loopCount = realBlockLength / tileNum;
        for (uint32_t i = 0; i < loopCount; i++) {
            CopyIn(i * tileNum, tileNum);
            Compute(i);
            CopyOut(i * tileNum, tileNum);
        }
        // 尾块：不足 tileNum 的部分
        uint32_t tail = realBlockLength - loopCount * tileNum;
        if (tail > 0) {
            CopyIn(loopCount * tileNum, tail);
            Compute(loopCount);
            CopyOut(loopCount * tileNum, tail);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> inLocal = inQueue.AllocTensor<half>();
        DataCopyPad(inLocal, selfGm[offset], DataCopyExtParams{1, len * sizeof(half), 0, 0},
                    DataCopyPadExtParams<half>{false, 0, 0, 0});
        inQueue.EnQue(inLocal);
    }

    __aicore__ inline void Compute(uint32_t progress)
    {
        LocalTensor<half> inLocal = inQueue.DeQue<half>();
        LocalTensor<half> outLocal = outQueue.AllocTensor<half>();
        // 向量化 1/sqrt(x)：整块 vrsqrt 等效指令，无标量循环
        Rsqrt(outLocal, inLocal, tileNum);
        outQueue.EnQue<half>(outLocal);
        inQueue.FreeTensor(inLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> outLocal = outQueue.DeQue<half>();
        // 原位写回 self 同一块 GM 内存
        DataCopyPad(selfGm[offset], outLocal, DataCopyExtParams{1, len * sizeof(half), 0, 0});
        outQueue.FreeTensor(outLocal);
    }

private:
    TPipe pipe;
    GlobalTensor<half> selfGm;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueue;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueue;
    uint32_t tileNum = 0;
    uint32_t blockLength = 0;
    uint32_t realBlockLength = 0;
};

extern "C" __global__ __aicore__ void inplace_rsqrt(__gm__ uint8_t* self, __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelInplaceRsqrt op;
    op.Init(self, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}
