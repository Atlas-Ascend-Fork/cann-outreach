#include "kernel_operator.h"
#include "add_custom_tiling.h"

namespace {

constexpr uint32_t kTileElements = 1024;
constexpr uint32_t kBufferCount = 1;

class AddKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint64_t count)
    {
        count_ = count;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), count);
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), count);
        z_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z), count);
        pipe_.InitBuffer(xQueue_, kBufferCount, kTileElements * sizeof(half));
        pipe_.InitBuffer(yQueue_, kBufferCount, kTileElements * sizeof(half));
        pipe_.InitBuffer(zQueue_, kBufferCount, kTileElements * sizeof(half));
    }

    __aicore__ inline void Run()
    {
        for (uint64_t offset = 0; offset < count_; offset += kTileElements) {
            const uint64_t remaining = count_ - offset;
            const uint32_t length = remaining < kTileElements
                ? static_cast<uint32_t>(remaining) : kTileElements;
            const AscendC::DataCopyExtParams copy{
                1, length * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
            const AscendC::DataCopyPadExtParams<half> pad{false, 0, 0, 0};

            auto xLocal = xQueue_.AllocTensor<half>();
            auto yLocal = yQueue_.AllocTensor<half>();
            AscendC::DataCopyPad(xLocal, x_[offset], copy, pad);
            AscendC::DataCopyPad(yLocal, y_[offset], copy, pad);
            xQueue_.EnQue(xLocal);
            yQueue_.EnQue(yLocal);

            xLocal = xQueue_.DeQue<half>();
            yLocal = yQueue_.DeQue<half>();
            auto zLocal = zQueue_.AllocTensor<half>();
            AscendC::Add(zLocal, xLocal, yLocal, length);
            zQueue_.EnQue(zLocal);
            xQueue_.FreeTensor(xLocal);
            yQueue_.FreeTensor(yLocal);

            zLocal = zQueue_.DeQue<half>();
            AscendC::DataCopyPad(z_[offset], zLocal, copy);
            zQueue_.FreeTensor(zLocal);
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferCount> xQueue_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferCount> yQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, kBufferCount> zQueue_;
    AscendC::GlobalTensor<half> x_, y_, z_;
    uint64_t count_;
};

} // namespace

extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.elementCount == 0) {
        return;
    }
    AddKernel kernel;
    kernel.Init(x, y, z, tilingData.elementCount);
    kernel.Run();
}
