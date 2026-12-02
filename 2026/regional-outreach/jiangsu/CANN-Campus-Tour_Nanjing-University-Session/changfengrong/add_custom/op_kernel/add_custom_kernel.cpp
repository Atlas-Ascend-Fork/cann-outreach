/**
 * add_custom 的 Kernel 侧实现。
 *
 * 对输入 x、y 执行逐元素加法，输出 z = x + y。
 * 数据类型：float16；数据格式：ND；shape：[N2, N1]（已折叠为一维长度 totalLength 处理）。
 */
#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 2;  // 双缓冲，page 表项数

class KernelAddCustom {
 public:
    __aicore__ inline KernelAddCustom() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength,
                                uint32_t tileNum,
                                uint32_t blockLength,
                                uint32_t tailLength) {
        this->blockLength = blockLength;
        this->tileNum = tileNum;
        this->tailLength = tailLength;

        // Global Memory 上的输入输出缓冲区
        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * blockLength,
                            blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * blockLength,
                            blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockIdx() * blockLength,
                            blockLength);

        // pipe 为每个队列分配 buffer：blockLength 个 half，按 32 字节对齐
        pipe.InitBuffer(inQueueX, BUFFER_NUM, blockLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, blockLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, blockLength * sizeof(half));
    }

    __aicore__ inline void Process() {
        constexpr int32_t loopCount = 1;  // 每个核一次搬入一个 blockLength 大小的分块
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

 private:
    __aicore__ inline void CopyIn(int32_t progress) {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm, blockLength);
        DataCopy(yLocal, yGm, blockLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress) {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, blockLength);  // z = x + y

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress) {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm, zLocal, blockLength);
        outQueueZ.FreeTensor(zLocal);
    }

 private:
    TPipe pipe;
    GlobalTensor<half> xGm, yGm, zGm;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    uint32_t blockLength = 0;  // 本核处理的元素个数
    uint32_t tileNum = 0;
    uint32_t tailLength = 0;
};

/**
 * Kernel 入口：由 tiling 传入 totalLength / tileNum / blockLength / tailLength。
 */
extern "C" __global__ __aicore__ void add_custom_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                        GM_ADDR tiling) {
    GET_TILING_DATA(tilingData, tiling);
    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum,
            tilingData.blockLength, tilingData.tailLength);
    if (TILING_KEY_IS(0)) {
        op.Process();
    }
}
