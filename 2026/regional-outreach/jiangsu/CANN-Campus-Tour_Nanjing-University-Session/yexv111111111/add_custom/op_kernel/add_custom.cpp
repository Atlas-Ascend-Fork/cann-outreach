#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t DMA_ALIGN_ELEMENTS = 16;  // 32-byte DMA alignment for float16.

__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                               const AddCustomTilingData& tiling)
    {
        totalLength = tiling.totalLength;
        blockLength = tiling.blockLength;
        tileLength = tiling.tileLength;
        coreLength = 0U;

        const uint64_t blockOffset =
            static_cast<uint64_t>(GetBlockIdx()) * blockLength;
        if (blockLength == 0U || tileLength == 0U ||
            blockOffset >= totalLength) {
            return;
        }

        coreOffset = static_cast<uint32_t>(blockOffset);
        const uint32_t remaining = totalLength - coreOffset;
        coreLength = blockLength < remaining ? blockLength : remaining;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x) + coreOffset,
                            coreLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y) + coreOffset,
                            coreLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z) + coreOffset,
                            coreLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM,
                        tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM,
                        tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM,
                        tileLength * sizeof(half));
    }

    __aicore__ inline bool HasWork() const
    {
        return coreLength > 0U;
    }

    __aicore__ inline void Process()
    {
        for (uint32_t offset = 0U; offset < coreLength;
             offset += tileLength) {
            const uint32_t remaining = coreLength - offset;
            const uint32_t currentLength =
                tileLength < remaining ? tileLength : remaining;
            CopyIn(offset, currentLength);
            Compute(currentLength);
            CopyOut(offset, currentLength);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();

        if (length % DMA_ALIGN_ELEMENTS == 0U) {
            // 32 字节对齐的整块走普通 DataCopy，避免 pad 检查开销。
            DataCopy(xLocal, xGm[offset], length);
            DataCopy(yLocal, yGm[offset], length);
        } else {
            DataCopyExtParams copyParams{
                1U, static_cast<uint32_t>(length * sizeof(half)), 0U, 0U, 0U};
            DataCopyPadExtParams<half> padParams{false, 0U, 0U, 0U};
            DataCopyPad(xLocal, xGm[offset], copyParams, padParams);
            DataCopyPad(yLocal, yGm[offset], copyParams, padParams);
        }

        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        // The DMA path handles arbitrary tails. Compute on the 32-byte-aligned
        // extent; CopyOut writes only the valid elements back to GM.
        const uint32_t computeLength = AlignUp(length, DMA_ALIGN_ELEMENTS);
        Add(zLocal, xLocal, yLocal, computeLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopyExtParams copyParams{
            1U, static_cast<uint32_t>(length * sizeof(half)), 0U, 0U, 0U};
        DataCopyPad(zGm[offset], zLocal, copyParams);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    uint32_t totalLength = 0U;
    uint32_t blockLength = 0U;
    uint32_t tileLength = 0U;
    uint32_t coreOffset = 0U;
    uint32_t coreLength = 0U;
};
}  // namespace

extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.totalLength == 0U) {
        return;
    }

    KernelAddCustom op;
    op.Init(x, y, z, tilingData);
    if (op.HasWork()) {
        op.Process();
    }
}
