#include "kernel_operator.h"
#include "relu_tiling.h"

namespace {

class ReluKernel {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, uint64_t count)
    {
        if (count == 0) {
            return;
        }
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), count);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), count);
        pipe_.InitBuffer(inputQueue_, 1, kReluTileElements * sizeof(half));
        pipe_.InitBuffer(outputQueue_, 1, kReluTileElements * sizeof(half));

        // Each core owns distinct tiles whose starts are aligned to 32 bytes.
        const uint64_t stride = static_cast<uint64_t>(AscendC::GetBlockNum()) * kReluTileElements;
        for (uint64_t offset = static_cast<uint64_t>(AscendC::GetBlockIdx()) * kReluTileElements;
             offset < count; offset += stride) {
            const uint64_t remaining = count - offset;
            const uint32_t length = remaining < kReluTileElements ? static_cast<uint32_t>(remaining)
                                                                  : kReluTileElements;
            RunTile(offset, length);
        }
    }

private:
    __aicore__ inline void RunTile(uint64_t offset, uint32_t length)
    {
        AscendC::DataCopyExtParams copy{};
        copy.blockCount = 1;
        copy.blockLen = length * sizeof(half);
        AscendC::DataCopyPadExtParams<half> pad{};

        auto xLocal = inputQueue_.AllocTensor<half>();
        AscendC::DataCopyPad(xLocal, input_[offset], copy, pad);
        inputQueue_.EnQue(xLocal);

        xLocal = inputQueue_.DeQue<half>();
        auto yLocal = outputQueue_.AllocTensor<half>();
        AscendC::Relu(yLocal, xLocal, length);
        outputQueue_.EnQue(yLocal);
        inputQueue_.FreeTensor(xLocal);

        // Write only valid elements, including when the last tile is unaligned.
        yLocal = outputQueue_.DeQue<half>();
        AscendC::DataCopyPad(output_[offset], yLocal, copy);
        outputQueue_.FreeTensor(yLocal);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inputQueue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outputQueue_;
    AscendC::GlobalTensor<half> input_;
    AscendC::GlobalTensor<half> output_;
};

}  // namespace

extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ReluTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReluTilingData, data, tiling);
    ReluKernel kernel;
    kernel.Run(x, y, data.elementCount);
}
