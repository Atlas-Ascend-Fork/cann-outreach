/**
 * add_custom 算子 Kernel 侧实现（Device/Kernel 侧，Ascend C）
 *
 * 功能：对输入张量 x、y 执行逐元素加法 z = x + y。
 *       x/y/z 均为 float16，ND 格式，shape 为 [N2, N1]。
 *
 * 计算流程（单个 AI Core）：
 *   Loop:
 *     1. Global Memory -> Unified Buffer，搬入 x/y 的分片
 *     2. UB 内执行向量加法 Add(z, x, y)
 *     3. Unified Buffer -> Global Memory，搬出 z 的分片
 */

#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // double buffer 深度

class KernelAddCustom {
public:
    __aicore__ KernelAddCustom() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        this->totalLength = totalLength;
        this->tileNum = tileNum;
        // 每个分片的元素个数
        blockLength = totalLength / tileNum;
        // 32B 对齐后每分片所需字节数
        blockLengthAligned = blockLength * sizeof(half);

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), totalLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), totalLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z), totalLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, blockLengthAligned);
        pipe.InitBuffer(inQueueY, BUFFER_NUM, blockLengthAligned);
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, blockLengthAligned);
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < tileNum; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * blockLength], blockLengthAligned);
        DataCopy(yLocal, yGm[progress * blockLength], blockLengthAligned);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, blockLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * blockLength], zLocal, blockLengthAligned);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    GlobalTensor<half> xGm, yGm, zGm;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    uint32_t totalLength = 0;
    uint32_t blockLength = 0;
    uint32_t blockLengthAligned = 0;
    uint32_t tileNum = 1;
};

/**
 * Kernel 入口：tiling 参数通过 Global Memory 传入
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR tilingGm)
{
    const AddCustomTilingData *tiling =
        reinterpret_cast<const AddCustomTilingData *>(tilingGm);
    KernelAddCustom op;
    op.Init(x, y, z, tiling->totalLength, tiling->tileNum);
    op.Process();
}
