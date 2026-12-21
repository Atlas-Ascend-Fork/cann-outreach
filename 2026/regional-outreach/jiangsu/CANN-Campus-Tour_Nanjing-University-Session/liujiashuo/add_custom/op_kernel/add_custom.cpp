/**
 * add_custom 算子 Kernel 侧实现
 *
 * 功能：z = x + y（逐元素加法，float16，ND）
 * 计算流程：
 *   1. 从 TilingData 读取单核处理规模
 *   2. 按 loopCount 次迭代，每次从 GM 加载 tileNumPerBlock * calculateCount 个元素
 *   3. 在 UB 中执行向量加法 Add
 *   4. 将结果写回 GM
 */
#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;  // 双缓冲，提升访存与计算重叠度

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom()
    {
        cap_ = 32 * 1024;  // UB 容量上限（字节），按 32KB 规划
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                               addCustomTilingData *tiling)
    {
        xGm.SetGlobalBuffer((__half *)x, tiling->totalLength);
        yGm.SetGlobalBuffer((__half *)y, tiling->totalLength);
        zGm.SetGlobalBuffer((__half *)z, tiling->totalLength);

        totalLength_ = tiling->totalLength;
        calculateCount_ = tiling->calculateCount;
        totalCount_ = tiling->totalCount;
        blockDim_ = tiling->blockDim;
        loopCount_ = tiling->loopCount;
        tileNumPerBlock_ = tiling->tileNumPerBlock;

        pipe.InitBuffer(inQueueX_, BUFFER_NUM, blockDim_);
        pipe.InitBuffer(inQueueY_, BUFFER_NUM, blockDim_);
        pipe.InitBuffer(outQueueZ_, BUFFER_NUM, blockDim_);
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < loopCount_; i++) {
            uint32_t offset = i * calculateCount_;
            uint32_t copyCount = CalculateCopyCount(offset);

            CopyIn(offset, copyCount);
            Compute(copyCount);
            CopyOut(offset, copyCount);
        }
    }

private:
    __aicore__ inline uint32_t CalculateCopyCount(uint32_t offset)
    {
        uint32_t copyCount = blockDim_;
        if (offset + copyCount > totalLength_) {
            copyCount = (totalLength_ - offset) * static_cast<uint32_t>(sizeof(float16));
        }
        return copyCount;
    }

    __aicore__ inline void CopyIn(uint32_t offset, uint32_t copyCount)
    {
        LocalTensor<float16> xLocal = inQueueX_.AllocTensor<float16>();
        DataCopy(xLocal, xGm[offset], copyCount);
        inQueueX_.EnQue(xLocal);

        LocalTensor<float16> yLocal = inQueueY_.AllocTensor<float16>();
        DataCopy(yLocal, yGm[offset], copyCount);
        inQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t copyCount)
    {
        LocalTensor<float16> xLocal = inQueueX_.DeQue<float16>();
        LocalTensor<float16> yLocal = inQueueY_.DeQue<float16>();
        LocalTensor<float16> zLocal = outQueueZ_.AllocTensor<float16>();

        Add(zLocal, xLocal, yLocal, copyCount / static_cast<uint32_t>(sizeof(float16)));

        outQueueZ_.EnQue(zLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t copyCount)
    {
        LocalTensor<float16> zLocal = outQueueZ_.DeQue<float16>();
        DataCopy(zGm[offset], zLocal, copyCount);
        outQueueZ_.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ_;
    GlobalTensor<float16> xGm;
    GlobalTensor<float16> yGm;
    GlobalTensor<float16> zGm;

    uint32_t cap_;
    uint32_t totalLength_ = 0;
    uint32_t calculateCount_ = 0;
    uint32_t totalCount_ = 0;
    uint32_t blockDim_ = 0;
    uint32_t loopCount_ = 0;
    uint32_t tileNumPerBlock_ = 0;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (GET_TILING_KEY() == 0) {
        KernelAddCustom op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    }
}