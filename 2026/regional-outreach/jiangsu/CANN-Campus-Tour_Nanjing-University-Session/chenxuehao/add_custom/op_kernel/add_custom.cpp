/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现：对 float16 张量逐元素执行 z = x + y。
 *
 * 采用双缓冲（BUFFER_NUM = 2）流水线：CopyIn -> Compute -> CopyOut。
 * 输入 shape 为二维 [N2, N1]，在核内按一维连续内存处理，总元素数为 N2 * N1。
 */
#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

namespace {
constexpr uint32_t BUFFER_NUM = 2;
}  // namespace

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化：按 blockDim 均匀切分数据，设置 GlobalTensor 与队列缓冲。
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t blockDim,
                                uint32_t tileLength)
    {
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t blockNum = (blockDim == 0) ? 1 : blockDim;

        // 将 totalLength 尽量均分到各核，余数依次分给编号靠前的核。
        const uint32_t baseLength = totalLength / blockNum;
        const uint32_t remainder = totalLength % blockNum;
        if (blockIdx < remainder) {
            this->blockLength = baseLength + 1;
            this->gmOffset = (baseLength + 1) * blockIdx;
        } else {
            this->blockLength = baseLength;
            this->gmOffset = (baseLength + 1) * remainder + baseLength * (blockIdx - remainder);
        }
        this->tileLength = tileLength;

        // 各核只负责自己切分到的一段连续数据。
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x) + this->gmOffset, this->blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y) + this->gmOffset, this->blockLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z) + this->gmOffset, this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    /**
     * @brief 主处理流程：逐块搬入、计算、搬出，覆盖本核负责的全部数据。
     */
    __aicore__ inline void Process()
    {
        uint32_t offset = 0;
        while (offset < this->blockLength) {
            uint32_t curLen = this->tileLength;
            if (curLen > this->blockLength - offset) {
                curLen = this->blockLength - offset;
            }
            CopyIn(offset, curLen);
            Compute(curLen);
            CopyOut(offset, curLen);
            offset += curLen;
        }
    }

private:
    /** @brief 将 x、y 的一段数据从 Global Memory 搬入 Local Memory。 */
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t curLen)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();

        AscendC::DataCopy(xLocal, xGm[offset], curLen);
        AscendC::DataCopy(yLocal, yGm[offset], curLen);

        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    /** @brief 调用矢量加法指令，完成 zLocal = xLocal + yLocal。 */
    __aicore__ inline void Compute(uint32_t curLen)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        AscendC::LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        AscendC::Add(zLocal, xLocal, yLocal, curLen);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    /** @brief 将计算结果从 Local Memory 搬出到 Global Memory。 */
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t curLen)
    {
        AscendC::LocalTensor<half> zLocal = outQueueZ.DeQue<half>();

        AscendC::DataCopy(zGm[offset], zLocal, curLen);

        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;

    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> yGm;
    AscendC::GlobalTensor<half> zGm;

    uint32_t blockLength = 0;
    uint32_t gmOffset = 0;
    uint32_t tileLength = 0;
};

/**
 * @brief 核函数入口。参数顺序由算子原型决定：输入、输出、workspace、tiling。
 */
extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;

    // 反序列化 Host 侧 SaveToBuffer 写入的 TilingData。
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.blockDim, tilingData.tileLength);
    op.Process();
}
