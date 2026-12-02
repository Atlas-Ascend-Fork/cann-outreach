/**
 * InplaceRsqrt 算子 Kernel 侧类声明
 *
 * 原位计算 self = 1 / sqrt(self)，覆盖输入张量内存。
 * 核心计算接口为 LocalTensor<T> self（T = half），使用 AscendC::Rsqrt
 * 向量指令批量处理，不写标量循环。
 */
#ifndef INPLACE_RSQRT_KERNEL_H
#define INPLACE_RSQRT_KERNEL_H

#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 2;

class KernelInplaceRsqrt {
public:
    __aicore__ inline KernelInplaceRsqrt() {}

    __aicore__ inline void Init(GM_ADDR self, uint32_t blockLength,
                                uint32_t tileNum, uint32_t tileLength) {
        this->blockLength = blockLength;
        this->tileNum = tileNum;
        this->tileLength = tileLength;

        // 原位：输入与输出共用同一段 GM，只设置一个 GlobalTensor
        const uint32_t offset = blockLength * AscendC::GetBlockIdx();
        selfGm.SetGlobalBuffer((__gm__ half*)self + offset, blockLength);

        // 一个队列即可：搬入 -> 原地计算 -> 搬回同一地址
        pipe.InitBuffer(selfQueue, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process() {
        const int32_t loopCount = (int32_t)(tileNum * BUFFER_NUM);
        for (int32_t i = 0; i < loopCount; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress) {
        AscendC::LocalTensor<half> selfLocal = selfQueue.AllocTensor<half>();
        AscendC::DataCopy(selfLocal, selfGm[progress * tileLength], tileLength);
        selfQueue.EnQue(selfLocal);
    }

    /**
     * 原位计算核心接口：输入参数为 LocalTensor<T> self（T = half）。
     * Rsqrt 底层即 vrsqrt 向量指令，dst 与 src 同为 self，直接覆盖其内存。
     */
    template <typename T>
    __aicore__ inline void InplaceRsqrt(AscendC::LocalTensor<T>& self, uint32_t count) {
        AscendC::Rsqrt(self, self, count);  // self = 1 / sqrt(self)
    }

    __aicore__ inline void Compute(int32_t progress) {
        AscendC::LocalTensor<half> selfLocal = selfQueue.DeQue<half>();
        InplaceRsqrt<half>(selfLocal, tileLength);  // 批量向量化，原地覆盖
        selfQueue.EnQue<half>(selfLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress) {
        AscendC::LocalTensor<half> selfLocal = selfQueue.DeQue<half>();
        // 原位：写回输入张量自身的 GM 地址
        AscendC::DataCopy(selfGm[progress * tileLength], selfLocal, tileLength);
        selfQueue.FreeTensor(selfLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> selfQueue;
    AscendC::GlobalTensor<half> selfGm;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
};

#endif  // INPLACE_RSQRT_KERNEL_H
