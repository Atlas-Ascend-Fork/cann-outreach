/**
 * @file add_custom.cpp
 * @brief add_custom 的 Ascend C Kernel 实现：z = x + y。
 *
 * 支持输入输出均为 2 维、float16、ND 格式；Kernel 侧把 [N2, N1] 视为连续
 * 一维内存处理。实现要点：
 *   1. 多核切分：每个 AI Core 处理连续的一段 blockLength 个元素，最后一个
 *      核处理不足 blockLength 的剩余元素；
 *   2. 核内切分：每个核再按 tileLength 分块，使用 TQue 双缓冲把
 *      "GM -> UB 搬运、向量 Add、UB -> GM 搬运" 组成流水；
 *   3. 尾块处理：输入和输出尾块使用 DataCopyPad，避免非 32 Byte 对齐时
 *      越界访问；多算出的对齐元素不会写回 GM。
 */

#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kBufferNum = 2;       // 每个 TQue 的 buffer 份数，用于双缓冲
constexpr uint32_t kHalfPerBlock = 16;   // 16 个 float16 恰好是 32 Byte

__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align)
{
    return (value + align - 1U) / align * align;
}

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
    {
        const __gm__ AddCustomTilingData* tilingData =
            reinterpret_cast<const __gm__ AddCustomTilingData*>(tiling);

        totalLength_ = tilingData->totalLength;
        blockLength_ = tilingData->blockLength;
        tileLength_ = tilingData->tileLength;
        blockNum_ = tilingData->blockNum;
        coreLength_ = 0;
        used_ = false;

        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blockIdx >= blockNum_ || blockLength_ == 0U || tileLength_ == 0U) {
            return;
        }

        const uint64_t start = static_cast<uint64_t>(blockIdx) * blockLength_;
        if (start >= totalLength_) {
            return;
        }

        const uint64_t remain = static_cast<uint64_t>(totalLength_) - start;
        coreLength_ = static_cast<uint32_t>(remain < blockLength_ ? remain : blockLength_);
        if (coreLength_ == 0U) {
            return;
        }

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x) + start, coreLength_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y) + start, coreLength_);
        zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z) + start, coreLength_);

        pipe_.InitBuffer(inQueueX_, kBufferNum, tileLength_ * sizeof(half));
        pipe_.InitBuffer(inQueueY_, kBufferNum, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueueZ_, kBufferNum, tileLength_ * sizeof(half));
        used_ = true;
    }

    __aicore__ inline void Process()
    {
        if (!used_ || coreLength_ == 0U) {
            return;
        }

        const uint32_t loopCount = (coreLength_ + tileLength_ - 1U) / tileLength_;
        for (uint32_t i = 0U; i < loopCount; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline uint32_t GetTileLength(uint32_t progress) const
    {
        const uint32_t offset = progress * tileLength_;
        const uint32_t remain = coreLength_ - offset;
        return (remain < tileLength_) ? remain : tileLength_;
    }

    __aicore__ inline void CopyIn(uint32_t progress)
    {
        const uint32_t offset = progress * tileLength_;
        const uint32_t len = GetTileLength(progress);

        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY_.AllocTensor<half>();

        if (len == tileLength_) {
            // 完整 tile：长度和地址均按 32 Byte 对齐，使用高效 DataCopy。
            DataCopy(xLocal, xGm_[offset], len);
            DataCopy(yLocal, yGm_[offset], len);
        } else {
            const uint32_t alignedLen = AlignUp(len, kHalfPerBlock);
            DataCopyExtParams copyParams{1U, static_cast<uint32_t>(len * sizeof(half)), 0U, 0U, 0U};
            DataCopyPadExtParams<half> padParams{
                true, 0U, static_cast<uint8_t>(alignedLen - len), static_cast<half>(0)};
            DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
            DataCopyPad(yLocal, yGm_[offset], copyParams, padParams);
        }

        inQueueX_.EnQue(xLocal);
        inQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY_.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ_.AllocTensor<half>();

        // 向量指令按 32 Byte 对齐长度执行；尾部多算的元素留在 UB 中。
        const uint32_t calCount = AlignUp(GetTileLength(progress), kHalfPerBlock);
        Add(zLocal, xLocal, yLocal, calCount);

        outQueueZ_.EnQue(zLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t progress)
    {
        const uint32_t offset = progress * tileLength_;
        const uint32_t len = GetTileLength(progress);

        LocalTensor<half> zLocal = outQueueZ_.DeQue<half>();
        if (len == tileLength_) {
            DataCopy(zGm_[offset], zLocal, len);
        } else {
            DataCopyExtParams copyParams{1U, static_cast<uint32_t>(len * sizeof(half)), 0U, 0U, 0U};
            DataCopyPad(zGm_[offset], zLocal, copyParams);
        }
        outQueueZ_.FreeTensor(zLocal);
    }

private:
    TPipe pipe_;
    TQue<TPosition::VECIN, kBufferNum> inQueueX_;
    TQue<TPosition::VECIN, kBufferNum> inQueueY_;
    TQue<TPosition::VECOUT, kBufferNum> outQueueZ_;

    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;
    GlobalTensor<half> zGm_;

    uint32_t totalLength_ = 0U;
    uint32_t blockLength_ = 0U;
    uint32_t tileLength_ = 0U;
    uint32_t blockNum_ = 0U;
    uint32_t coreLength_ = 0U;
    bool used_ = false;
};

}  // namespace

/**
 * @brief add_custom Kernel 入口。
 *
 * workspace 当前未使用，保留该参数以符合 CANN 自定义算子的核函数签名约定。
 * tiling 指向 Device 上的 AddCustomTilingData。
 */
extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KernelAddCustom op;
    op.Init(x, y, z, tiling);
    op.Process();
}
