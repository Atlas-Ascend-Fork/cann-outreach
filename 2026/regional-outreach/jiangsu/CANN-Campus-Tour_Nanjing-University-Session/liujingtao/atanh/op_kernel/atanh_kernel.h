/**
 * atanh 算子 Kernel 声明
 *
 * 计算公式: atanh(x) = 0.5 * ln((1 + x) / (1 - x))
 * 输入输出: 1 输入 1 输出, float16, ND, 4 维 [N4, N3, N2, N1]
 */
#ifndef ATANH_KERNEL_H
#define ATANH_KERNEL_H

#include "kernel_operator.h"

class AtanhKernel {
public:
    ATANH_KERNEL_INIT(const AtanhKernel &) = delete;
    AtanhKernel &operator=(const AtanhKernel &) = delete;

    __aicore__ inline AtanhKernel()
    {
        pipeInit_();
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalSize, uint32_t perBlockIter)
    {
        totalSize_ = totalSize;
        perBlockIter_ = perBlockIter;
        inputGlobal_.SetGlobalBuffer((__gm __half *)x, totalSize);
        outputGlobal_.SetGlobalBuffer((__gm __half *)y, totalSize);
    }

    __aicore__ inline void Process()
    {
        uint32_t loopCount = (totalSize_ + (perBlockIter_ * BLOCK_LEN) - 1) / (perBlockIter_ * BLOCK_LEN);
        for (uint32_t i = 0; i < loopCount; i++) {
            uint32_t offset = i * perBlockIter_ * BLOCK_LEN;
            uint32_t calcLen = Min(perBlockIter_ * BLOCK_LEN, totalSize_ - offset);
            CopyIn(offset, calcLen);
            Compute(calcLen);
            CopyOut(offset, calcLen);
        }
    }

private:
    static constexpr uint32_t BUFFER_NUM = 2;
    static constexpr uint32_t BLOCK_LEN = 128;  // 单次处理元素数，与 buffer 容量一致

    __aicore__ inline void CopyIn(uint32_t offset, uint32_t calcLen)
    {
        LocalTensor<__half> inputLocal = inputQueue_.AllocTensor<__half>();
        DataCopy(inputLocal, inputGlobal_[offset], calcLen);
        inputQueue_.EnQue(inputLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t calcLen)
    {
        LocalTensor<__half> outputLocal = outputQueue_.DeQue<__half>();
        DataCopy(outputGlobal_[offset], outputLocal, calcLen);
        outputQueue_.FreeTensor(outputLocal);
    }

    __aicore__ inline void pipeInit_()
    {
        pipeConfig_.queueNum = BUFFER_NUM;
        inputQueue_.Init<TPIPE_BUF>(pipeConfig_);
        outputQueue_.Init<TPIPE_BUF>(pipeConfig_);
    }

    TPipe pipeConfig_;
    TQue<QUE_POSITION::VEC_OUT, BUFFER_NUM> inputQueue_;
    TQue<QUE_POSITION::VEC_OUT, BUFFER_NUM> outputQueue_;
    GlobalTensor<__half> inputGlobal_;
    GlobalTensor<__half> outputGlobal_;
    uint32_t totalSize_;
    uint32_t perBlockIter_;
};

extern "C" __global__ __aicore__ void atanh_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR tilingIn)
{
    AtanhKernel op;
    GET_TILING_DATA(tilingData, tilingIn);
    op.Init(x, y, tilingData.totalSize, tilingData.perBlockIter);
    op.Process();
}

#endif  // ATANH_KERNEL_H