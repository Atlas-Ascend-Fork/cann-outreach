#include "kernel_operator.h"

extern "C" __global__ __aicore__ void Relu(
    GM_ADDR x,
    GM_ADDR y,
    GM_ADDR tiling);

namespace AscendC {

constexpr uint32_t BUFFER_NUM = 2;  // double buffer

class KernelRelu {
public:
    __aicore__ KernelRelu() {}

    /**
     * 初始化：解析 tiling 信息并初始化 Pipe 内存管理
     * @param blockLength 本核处理的元素个数
     * @param tileLength 每次循环处理的元素个数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
        uint32_t blockLength, uint32_t tileLength)
    {
        this->blockLength_ = blockLength;
        this->tileLength_ = tileLength;

        xGm_.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * this->blockLength_,
            this->blockLength_);
        yGm_.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * this->blockLength_,
            this->blockLength_);

        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe_.InitBuffer(zeroQueue_, 1, tileLength_ * sizeof(half));
    }

    /**
     * 预填充零向量 buffer，Relu 计算时使用 y = max(x, 0)
     */
    __aicore__ inline void InitZero()
    {
        LocalTensor<half> zeroLocal = zeroQueue_.AllocTensor<half>();
        C::Broadcast(zeroLocal, 0, this->tileLength_);
        zeroQueue_.EnQue<half>(zeroLocal);
    }

    __aicore__ inline void Process()
    {
        InitZero();
        int32_t loopCount = this->blockLength_ / this->tileLength_;
        // 主循环，按 tileLength 对齐块处理
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
        // 处理尾块
        if (this->blockLength_ % this->tileLength_ != 0) {
            CopyInRemain(loopCount);
            ComputeRemain(loopCount);
            CopyOutRemain(loopCount);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        DataCopy(xLocal, xGm_[progress * this->tileLength_], this->tileLength_);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> zeroLocal = zeroQueue_.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY_.AllocTensor<half>();

        // y = max(x, 0)
        C::Maximum(yLocal, xLocal, zeroLocal, this->tileLength_);

        outQueueY_.EnQue<half>(yLocal);
        zeroQueue_.EnQue<half>(zeroLocal);
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY_.DeQue<half>();
        DataCopy(yGm_[progress * this->tileLength_], yLocal, this->tileLength_);
        outQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyInRemain(int32_t progress)
    {
        uint32_t remainLength = this->blockLength_ % this->tileLength_;
        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        DataCopy(xLocal, xGm_[progress * this->tileLength_], remainLength);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void ComputeRemain(int32_t progress)
    {
        uint32_t remainLength = this->blockLength_ % this->tileLength_;
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> zeroLocal = zeroQueue_.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY_.AllocTensor<half>();

        C::Maximum(yLocal, xLocal, zeroLocal, remainLength);

        outQueueY_.EnQue<half>(yLocal);
        zeroQueue_.EnQue<half>(zeroLocal);
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOutRemain(int32_t progress)
    {
        uint32_t remainLength = this->blockLength_ % this->tileLength_;
        LocalTensor<half> yLocal = outQueueY_.DeQue<half>();
        DataCopy(yGm_[progress * this->tileLength_], yLocal, remainLength);
        outQueueY_.FreeTensor(yLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    TQue<QuePosition::AIVIN, 1> zeroQueue_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;
    uint32_t blockLength_ = 0;  // 本核处理的总元素个数
    uint32_t tileLength_ = 0;   // 每次循环处理的元素个数
};

} // namespace AscendC

/**
 * Kernel 入口：逐元素计算 y = max(0, x)，float16，4 维 ND。
 * 4 维 shape 已在 Host 侧展平为一维总长度，按一维数据处理。
 */
extern "C" __global__ __aicore__ void Relu(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    KernelRelu op;
    uint32_t totalLen = ((__gm__ uint32_t *)tiling)[0];
    uint32_t tileLength = ((__gm__ uint32_t *)tiling)[5];
    op.Init(x, y, totalLen / GetBlockNum(), tileLength);
    op.Process();
}
