#include "kernel_operator.h"
using namespace AscendC;

template<typename T>
__global__ __aicore__ void ReluKernel(GM_ADDR x, GM_ADDR y, uint64_t totalElem) {
    Pipe pipe;
    GlobalTensor<T> inX(x);
    GlobalTensor<T> outY(y);

    uint64_t blockIdx = GetBlockIdx();
    uint64_t blockNum = GetBlockNum();
    uint64_t perBlock = (totalElem + blockNum - 1) / blockNum;
    uint64_t start = blockIdx * perBlock;
    uint64_t end = start + perBlock;
    if (end > totalElem) end = totalElem;
    uint64_t len = end - start;

    LocalTensor<T> localX = AllocTensor<T>(len);
    LocalTensor<T> localY = AllocTensor<T>(len);

    pipe.ReadStream(0, inX[start], localX, len);
    pipe.Wait();

    for (uint64_t i = 0; i < len; i++) {
        localY[i] = localX[i] > T(0) ? localX[i] : T(0);
    }

    pipe.WriteStream(0, localY, outY[start], len);
    pipe.Wait();

    FreeTensor(localX);
    FreeTensor(localY);
}

KERNEL_FUNC_REGISTER(ReluKernel<half>)