#include "add_custom_tiling.h"
#include "kernel_operator.h"

namespace {

constexpr uint32_t kBufferDepth = 1;
constexpr uint32_t kDmaAlignment = 32 / sizeof(half);
static_assert(kTileElements % kDmaAlignment == 0, "Tile must be 32-byte aligned");

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint64_t length)
    {
        xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), length);
        yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), length);
        zGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z), length);

        constexpr uint32_t tileBytes = kTileElements * sizeof(half);
        pipe.InitBuffer(xQueue, kBufferDepth, tileBytes);
        pipe.InitBuffer(yQueue, kBufferDepth, tileBytes);
        pipe.InitBuffer(zQueue, kBufferDepth, tileBytes);
    }

    __aicore__ inline void Run(uint64_t length)
    {
        const uint64_t step = static_cast<uint64_t>(AscendC::GetBlockNum()) * kTileElements;
        for (uint64_t offset = static_cast<uint64_t>(AscendC::GetBlockIdx()) * kTileElements;
             offset < length; offset += step) {
            const uint64_t remaining = length - offset;
            const uint32_t count = remaining < kTileElements ? static_cast<uint32_t>(remaining) : kTileElements;
            AddTile(offset, count);
        }
    }

private:
    __aicore__ inline void AddTile(uint64_t offset, uint32_t count)
    {
        const uint32_t paddedCount = (count + kDmaAlignment - 1) / kDmaAlignment * kDmaAlignment;
        const AscendC::DataCopyExtParams copy{1, count * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<half> padding{
            true, 0, static_cast<uint8_t>(paddedCount - count), 0};

        auto x = xQueue.AllocTensor<half>();
        auto y = yQueue.AllocTensor<half>();
        AscendC::DataCopyPad(x, xGlobal[offset], copy, padding);
        AscendC::DataCopyPad(y, yGlobal[offset], copy, padding);
        xQueue.EnQue(x);
        yQueue.EnQue(y);

        x = xQueue.DeQue<half>();
        y = yQueue.DeQue<half>();
        auto z = zQueue.AllocTensor<half>();
        AscendC::Add(z, x, y, paddedCount);
        zQueue.EnQue(z);
        xQueue.FreeTensor(x);
        yQueue.FreeTensor(y);

        z = zQueue.DeQue<half>();
        // Only the original bytes are written back, including for the final tile.
        AscendC::DataCopyPad(zGlobal[offset], z, copy);
        zQueue.FreeTensor(z);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, kBufferDepth> xQueue;
    AscendC::TQue<AscendC::QuePosition::VECIN, kBufferDepth> yQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kBufferDepth> zQueue;
    AscendC::GlobalTensor<half> xGlobal;
    AscendC::GlobalTensor<half> yGlobal;
    AscendC::GlobalTensor<half> zGlobal;
};

}  // namespace

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;

    if (tilingData.length == 0) {
        return;
    }
    KernelAddCustom kernel;
    kernel.Init(x, y, z, tilingData.length);
    kernel.Run(tilingData.length);
}
