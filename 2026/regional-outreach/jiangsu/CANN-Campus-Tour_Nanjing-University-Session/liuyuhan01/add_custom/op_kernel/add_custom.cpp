/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Kernel-side implementation of AddCustom: z = x + y, element-wise, FP16.
 *
 * Pipeline: MTE2 copies a tile of x/y from HBM to UB, the Vector unit adds the
 * two tiles, and MTE3 copies the result tile back to HBM. Two double-buffered
 * queues decouple the two transfers from the computation, and hard-event flags
 * (SetFlag/WaitFlag) keep the pipeline in order.
 */
#include <cstdint>

#include "kernel_operator.h"
#include "add_custom_tiling.h"

namespace {
constexpr int32_t BUFFER_NUM = 2; // double buffering for each queue
}

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Y));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Z));
    }

    __aicore__ inline void Process()
    {
        const int32_t loopCount = this->tileNum * BUFFER_NUM;

        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, BUFFER_NUM>(0, tileLength);
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, BUFFER_NUM>(0, tileLength);
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, BUFFER_NUM>(0, tileLength);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);

        for (int32_t i = 0; i < loopCount; i++) {
            const int32_t bufIdx = i % BUFFER_NUM;
            const int32_t eventMte2 = (i % 2 == 0) ? EVENT_ID0 : EVENT_ID1;
            const int32_t eventV = (i % 2 == 0) ? EVENT_ID0 : EVENT_ID1;

            // Wait until MTE2 finished writing the buffer that we are about to overwrite.
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventMte2);

            // MTE2: copy tile i of x / y from HBM to the next UB buffer.
            AscendC::DataCopy(xLocal[bufIdx], xGm[i * this->tileLength], this->tileLength);
            AscendC::DataCopy(yLocal[bufIdx], yGm[i * this->tileLength], this->tileLength);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventMte2);

            // Wait until MTE2 has the two input tiles in UB.
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventMte2);

            // Wait until MTE3 finished copying out the previous z tile (buffer reuse).
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventV);

            // Vector: z = x + y.
            AscendC::Add(zLocal[bufIdx], xLocal[bufIdx], yLocal[bufIdx], this->tileLength);

            // Tell MTE3 that z is ready.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventV);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventV);

            // MTE3: copy the result tile from UB back to HBM.
            AscendC::DataCopy(zGm[i * this->tileLength], zLocal[bufIdx], this->tileLength);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventV);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileLength;
};

extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                                 __gm__ uint8_t *z, __gm__ uint8_t *workspace,
                                                 __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData); // bind the tiling data type
    GET_TILING_DATA(tilingData, tiling);          // deserialize the tiling buffer

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}
