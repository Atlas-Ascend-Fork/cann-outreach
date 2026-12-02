/**
 * add_custom.cpp — Ascend C 逐元素加法算子
 *
 * 功能：z = x + y（逐元素）
 * 形状：2D [N2, N1]（核内按展平后的总长度处理）
 * 类型：float16 (half)
 * 格式：ND
 *
 * tiling 缓冲区布局（uint32）：
 *   [0] totalLength  总元素数（host 侧保证可被 AI Core 数整除）
 *   [1] tileLength   单次搬入/计算的分片长度（须为 16 的倍数，保证 32B 对齐）
 */
#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;  // 双缓冲深度

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileLength) {
        this->tileLength = tileLength;
        this->blockLength = totalLength / GetBlockNum();
        uint32_t startOffset = blockLength * GetBlockIdx();

        xGm.SetGlobalBuffer((__gm__ half*)x + startOffset, blockLength);
        yGm.SetGlobalBuffer((__gm__ half*)y + startOffset, blockLength);
        zGm.SetGlobalBuffer((__gm__ half*)z + startOffset, blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process() {
        uint32_t loopCount = blockLength / tileLength;
        for (uint32_t i = 0; i < loopCount; ++i) {
            CopyIn(i * tileLength, tileLength, false);
            Compute(tileLength);
            CopyOut(i * tileLength, tileLength, false);
        }
        uint32_t rem = blockLength - loopCount * tileLength;
        if (rem > 0) {  // 尾块：按对齐 tile 计算，仅拷回有效长度
            CopyIn(loopCount * tileLength, rem, true);
            Compute(tileLength);
            CopyOut(loopCount * tileLength, rem, true);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t count, bool pad) {
        LocalTensor<half> x = inQueueX.AllocTensor<half>();
        LocalTensor<half> y = inQueueY.AllocTensor<half>();
        if (pad) {  // 尾块非对齐搬运
            DataCopyParams p;
            p.blockCount = 1;
            p.blockLen = count * sizeof(half);
            p.srcStride = 0;
            p.dstStride = 0;
            DataCopyPad(x, xGm[offset], p);
            DataCopyPad(y, yGm[offset], p);
        } else {
            DataCopy(x, xGm[offset], count);
            DataCopy(y, yGm[offset], count);
        }
        inQueueX.EnQue(x);
        inQueueY.EnQue(y);
    }

    __aicore__ inline void Compute(uint32_t count) {
        LocalTensor<half> x = inQueueX.DeQue<half>();
        LocalTensor<half> y = inQueueY.DeQue<half>();
        LocalTensor<half> z = outQueueZ.AllocTensor<half>();
        Add(z, x, y, count);  // 向量指令逐元素加法
        outQueueZ.EnQue<half>(z);
        inQueueX.FreeTensor(x);
        inQueueY.FreeTensor(y);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t count, bool pad) {
        LocalTensor<half> z = outQueueZ.DeQue<half>();
        if (pad) {
            DataCopyParams p;
            p.blockCount = 1;
            p.blockLen = count * sizeof(half);
            p.srcStride = 0;
            p.dstStride = 0;
            DataCopyPad(zGm[offset], z, p);
        } else {
            DataCopy(zGm[offset], z, count);
        }
        outQueueZ.FreeTensor(z);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, yGm, zGm;
    uint32_t blockLength = 0;
    uint32_t tileLength = 0;
};

/**
 * 算子入口
 * @param tiling host 侧写入的 [totalLength, tileLength]
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling) {
    KernelAddCustom op;
    uint32_t totalLength = *(__gm__ uint32_t*)tiling;
    uint32_t tileLength = *(__gm__ uint32_t*)(tiling + sizeof(uint32_t));
    op.Init(x, y, z, totalLength, tileLength);
    op.Process();
}
