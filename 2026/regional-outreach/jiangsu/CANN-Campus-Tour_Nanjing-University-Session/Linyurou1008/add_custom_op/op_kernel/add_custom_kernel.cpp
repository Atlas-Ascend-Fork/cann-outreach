/**
 * add_custom kernel implementation for Ascend C
 * Performs element-wise addition: z = x + y
 * Input shapes: [N2, N1], data type: float16, format: ND
 */

#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 2;

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                               uint32_t totalLength, uint32_t tileLength)
    {
        this->totalLength = totalLength;
        this->tileLength = tileLength;

        inputXGlobal.SetGlobalBuffer((__gm__ half *)x + blockIdx * tileLength);
        inputYGlobal.SetGlobalBuffer((__gm__ half *)y + blockIdx * tileLength);
        outputZGlobal.SetGlobalBuffer((__gm__ half *)z + blockIdx * tileLength);

        inputXLocal.AllocTensor<half>();
        inputYLocal.AllocTensor<half>();
        outputZLocal.AllocTensor<half>();

        dataCopy.SetSrcTensor(inputXLocal, inputXGlobal, tileLength);
        dataCopy.SetSrcTensor(inputYLocal, inputYGlobal, tileLength);
        dataCopy.SetDstTensor(outputZLocal, outputZGlobal, tileLength);
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = (totalLength + tileLength - 1) / tileLength;
        for (int32_t i = 0; i < loopCount; i++) {
            uint32_t curLen = (i == loopCount - 1) ? (totalLength - i * tileLength) : tileLength;
            CopyIn(curLen);
            Compute(curLen);
            CopyOut(curLen);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t curLen)
    {
        inputXLocal.AllocTensor<half>();
        DataCopy(inputXLocal, inputXGlobal, curLen * sizeof(half));
        inputXLocal.EnQue<half>();

        inputYLocal.AllocTensor<half>();
        DataCopy(inputYLocal, inputYGlobal, curLen * sizeof(half));
        yLocal.EnQue<half>();
    }

    __aicore__ inline void Compute(uint32_t curLen)
    {
        inputXLocal.DeQue<half>();
        inputYLocal.DeQue<half>();

        outputZLocal.AllocTensor<half>();
        Add<half>(outputZLocal, inputXLocal, inputYLocal, curLen);
        outputZLocal.EnQue<half>();

        inputXLocal.FreeTensor();
        inputYLocal.FreeTensor();
    }

    __aicore__ inline void CopyOut(uint32_t curLen)
    {
        outputZLocal.DeQue<half>();
        DataCopy(outputZGlobal, outputZLocal, curLen * sizeof(half));
        outputZLocal.EnQue<half>();
        outputZLocal.FreeTensor();
    }

private:
    TPQ::GlobalTensor<half> inputXGlobal;
    TPQ::GlobalTensor<half> inputYGlobal;
    TPQ::GlobalTensor<half> outputZGlobal;

    TPQ::LocalTensor<half> inputXLocal;
    TPQ::LocalTensor<half> inputYLocal;
    TPQ::LocalTensor<half> outputZLocal;

    TPQ::DataCopy dataCopy;

    uint32_t totalLength;
    uint32_t tileLength;
    int32_t blockIdx;
};

extern "C" __global__ __aicore__ void add_custom_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                          GM_ADDR tiling)
{
    REGISTER_OP_FILE
    kernel_operator::AddCustomTiling tilingParam;
    kernel_operator::GetTiling(tiling, tilingParam);

    KernelAddCustom op;
    op.blockIdx = GetBlockIdx();
    op.Init(x, y, z, tilingParam.totalLength, tilingParam.tileLength);
    op.Process();
}