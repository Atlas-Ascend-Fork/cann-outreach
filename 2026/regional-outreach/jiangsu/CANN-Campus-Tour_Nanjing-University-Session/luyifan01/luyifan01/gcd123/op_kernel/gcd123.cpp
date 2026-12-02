#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2; // double buffer
constexpr uint32_t TILE = 1024;    // 每次处理的元素数

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    uint32_t totalNum = tilingData.totalNum;
    uint32_t blockDim = tilingData.blockDim;
    uint32_t blockIdx = GetBlockIdx();

    // 将输出元素均分到各核（尾部核多处理 1 个余数元素）
    uint32_t perBlock = totalNum / blockDim;
    uint32_t remainder = totalNum % blockDim;
    uint32_t startIdx = blockIdx * perBlock + (blockIdx < remainder ? blockIdx : remainder);
    uint32_t count = perBlock + (blockIdx < remainder ? 1 : 0);
    if (count == 0) {
        return;
    }

    // 从 tiling 还原 4 维 shape，用于 broadcast 下标换算
    uint32_t sDim[4], oDim[4], outDim[4];
    for (int i = 0; i < 4; i++) {
        sDim[i] = tilingData.selfShape[i];
        oDim[i] = tilingData.otherShape[i];
        outDim[i] = tilingData.outShape[i];
    }
    // self / other 在输出各维上的步长（该维广播时步长为 0）
    uint32_t sStride[4], oStride[4];
    uint32_t sElem = 1, oElem = 1;
    for (int i = 3; i >= 0; i--) {
        sStride[i] = (sDim[i] == 1) ? 0 : sElem;
        oStride[i] = (oDim[i] == 1) ? 0 : oElem;
        sElem *= sDim[i];
        oElem *= oDim[i];
    }

    GlobalTensor<half> selfGM, otherGM, outGM;
    selfGM.SetGlobalBuffer(reinterpret_cast<__gm half *>(self));
    otherGM.SetGlobalBuffer(reinterpret_cast<__gm half *>(other));
    outGM.SetGlobalBuffer(reinterpret_cast<__gm half *>(out));

    TPipe pipe;
    pipe.InitBuffer(inQueueSelf, BUFFER_NUM, TILE * sizeof(half));
    pipe.InitBuffer(inQueueOther, BUFFER_NUM, TILE * sizeof(half));
    pipe.InitBuffer(outQueue, BUFFER_NUM, TILE * sizeof(half));

    for (uint32_t done = 0; done < count; done += TILE) {
        uint32_t cur = (count - done) < TILE ? (count - done) : TILE;
        uint32_t tileStart = startIdx + done;

        // 按输出下标逐点从 self/other 广播取数
        LocalTensor<half> selfLocal = inQueueSelf.AllocTensor<half>();
        LocalTensor<half> otherLocal = inQueueOther.AllocTensor<half>();
        for (uint32_t k = 0; k < cur; k++) {
            uint32_t idx = tileStart + k;
            uint32_t i0 = idx / (outDim[1] * outDim[2] * outDim[3]);
            uint32_t i1 = (idx / (outDim[2] * outDim[3])) % outDim[1];
            uint32_t i2 = (idx / outDim[3]) % outDim[2];
            uint32_t i3 = idx % outDim[3];
            uint32_t sOff = i0 * sStride[0] + i1 * sStride[1] + i2 * sStride[2] + i3 * sStride[3];
            uint32_t oOff = i0 * oStride[0] + i1 * oStride[1] + i2 * oStride[2] + i3 * oStride[3];
            selfLocal.SetValue(k, selfGM.GetValue(sOff));
            otherLocal.SetValue(k, otherGM.GetValue(oOff));
        }
        inQueueSelf.EnQue(selfLocal);
        inQueueOther.EnQue(otherLocal);

        LocalTensor<half> selfDeq = inQueueSelf.DeQue<half>();
        LocalTensor<half> otherDeq = inQueueOther.DeQue<half>();
        LocalTensor<half> outLocal = outQueue.AllocTensor<half>();

        // 辗转相除法求最大公约数（float16 承载整数值）
        for (uint32_t k = 0; k < cur; k++) {
            half a = selfDeq.GetValue(k);
            half b = otherDeq.GetValue(k);
            if (a < static_cast<half>(0)) {
                a = -a;
            }
            if (b < static_cast<half>(0)) {
                b = -b;
            }
            while (b > static_cast<half>(0)) {
                half r = a - static_cast<half>(static_cast<int32_t>(a / b)) * b; // a mod b
                a = b;
                b = r;
            }
            outLocal.SetValue(k, a);
        }
        outQueue.EnQue(outLocal);

        LocalTensor<half> outDeq = outQueue.DeQue<half>();
        // 输出连续写回 Global
        for (uint32_t k = 0; k < cur; k++) {
            outGM.SetValue(tileStart + k, outDeq.GetValue(k));
        }
        outQueue.FreeTensor(outDeq);
        inQueueSelf.FreeTensor(selfDeq);
        inQueueOther.FreeTensor(otherDeq);
    }
}
