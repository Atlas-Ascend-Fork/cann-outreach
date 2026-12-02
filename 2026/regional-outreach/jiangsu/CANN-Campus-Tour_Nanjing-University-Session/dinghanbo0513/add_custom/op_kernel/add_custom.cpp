/**
 * Kernel-side implementation for add_custom.
 *
 * The flattened element range is split evenly across the launched AI Vector
 * cores. Every core processes contiguous 4096-element tiles with double
 * buffering. The final tile of a core is copied with DataCopyPad, so arbitrary
 * [N2, N1] sizes (including non-32-byte tails) are supported.
 */

#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t TILE_DATA_NUM = 4096U;
}  // namespace

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
    {
        blockNum_ = GetBlockNum();
        if (blockNum_ == 0U) {
            blockNum_ = 1U;
        }
        blockIdx_ = GetBlockIdx();

        const uint32_t base = totalLength / blockNum_;
        const uint32_t remainder = totalLength % blockNum_;
        coreDataNum_ = base + (blockIdx_ < remainder ? 1U : 0U);
        if (coreDataNum_ == 0U) {
            return;
        }

        const uint32_t globalOffset =
            blockIdx_ * base + (blockIdx_ < remainder ? blockIdx_ : remainder);

        xGm_.SetGlobalBuffer((__gm__ half *)x + globalOffset, coreDataNum_);
        yGm_.SetGlobalBuffer((__gm__ half *)y + globalOffset, coreDataNum_);
        zGm_.SetGlobalBuffer((__gm__ half *)z + globalOffset, coreDataNum_);

        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, TILE_DATA_NUM * sizeof(half));
        pipe_.InitBuffer(inQueueY_, BUFFER_NUM, TILE_DATA_NUM * sizeof(half));
        pipe_.InitBuffer(outQueueZ_, BUFFER_NUM, TILE_DATA_NUM * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (coreDataNum_ == 0U) {
            return;
        }

        const uint32_t tileNum =
            (coreDataNum_ + TILE_DATA_NUM - 1U) / TILE_DATA_NUM;
        for (uint32_t i = 0U; i < tileNum; ++i) {
            const uint32_t offset = i * TILE_DATA_NUM;
            const uint32_t dataNum =
                (i + 1U == tileNum) ? (coreDataNum_ - offset) : TILE_DATA_NUM;
            CopyIn(offset, dataNum);
            Compute(dataNum);
            CopyOut(offset, dataNum);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t dataNum)
    {
        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY_.AllocTensor<half>();

        DataCopyExtParams copyParams{
            1U, static_cast<uint32_t>(dataNum * sizeof(half)), 0U, 0U, 0U};
        DataCopyPadExtParams<half> padParams{false, 0U, 0U, 0};

        DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        DataCopyPad(yLocal, yGm_[offset], copyParams, padParams);

        inQueueX_.EnQue(xLocal);
        inQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t dataNum)
    {
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY_.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ_.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, dataNum);

        outQueueZ_.EnQue(zLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t dataNum)
    {
        LocalTensor<half> zLocal = outQueueZ_.DeQue<half>();
        DataCopyExtParams copyParams{
            1U, static_cast<uint32_t>(dataNum * sizeof(half)), 0U, 0U, 0U};
        DataCopyPad(zGm_[offset], zLocal, copyParams);
        outQueueZ_.FreeTensor(zLocal);
    }

    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueY_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;
    GlobalTensor<half> zGm_;
    uint32_t blockNum_ = 0U;
    uint32_t blockIdx_ = 0U;
    uint32_t coreDataNum_ = 0U;
};

__global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                      GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;

    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(AddCustomTilingData, tilingData, tiling);

    if (tilingData.totalLength == 0U) {
        return;
    }

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength);
    op.Process();
}
