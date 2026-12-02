#include "kernel_operator.h"
#include "relu_tiling.h"

namespace {
constexpr uint32_t kBufferCount = 1;
using relu_config::kAlignmentElements;
using relu_config::kTileElements;

class ReluKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint64_t start, uint64_t count)
    {
        count_ = count;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x) + start, count);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y) + start, count);
        pipe_.InitBuffer(inputQueue_, kBufferCount, kTileElements * sizeof(half));
        pipe_.InitBuffer(outputQueue_, kBufferCount, kTileElements * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (uint64_t offset = 0; offset < count_; offset += kTileElements) {
            const uint64_t remaining = count_ - offset;
            const uint32_t valid = remaining < kTileElements ? static_cast<uint32_t>(remaining) : kTileElements;
            const uint32_t aligned = (valid + kAlignmentElements - 1) / kAlignmentElements * kAlignmentElements;
            CopyIn(offset, valid, aligned);
            Compute(aligned);
            CopyOut(offset, valid, aligned);
        }
    }

private:
    __aicore__ inline void CopyIn(uint64_t offset, uint32_t valid, uint32_t aligned)
    {
        auto local = inputQueue_.AllocTensor<half>();
        if (valid == aligned) {
            AscendC::DataCopy(local, xGm_[offset], valid);
        } else {
            const AscendC::DataCopyExtParams copy{1, valid * relu_config::kElementBytes, 0, 0, 0};
            const AscendC::DataCopyPadExtParams<half> pad{true, 0, static_cast<uint8_t>(aligned - valid), 0};
            AscendC::DataCopyPad(local, xGm_[offset], copy, pad);
        }
        inputQueue_.EnQue(local);
    }

    __aicore__ inline void Compute(uint32_t aligned)
    {
        auto x = inputQueue_.DeQue<half>();
        auto y = outputQueue_.AllocTensor<half>();
        AscendC::Relu(y, x, static_cast<int32_t>(aligned));
        outputQueue_.EnQue(y);
        inputQueue_.FreeTensor(x);
    }

    __aicore__ inline void CopyOut(uint64_t offset, uint32_t valid, uint32_t aligned)
    {
        auto local = outputQueue_.DeQue<half>();
        if (valid == aligned) {
            AscendC::DataCopy(yGm_[offset], local, valid);
        } else {
            const AscendC::DataCopyExtParams copy{1, valid * relu_config::kElementBytes, 0, 0, 0};
            AscendC::DataCopyPad(yGm_[offset], local, copy);
        }
        outputQueue_.FreeTensor(local);
    }

    uint64_t count_ = 0;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, kBufferCount> inputQueue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kBufferCount> outputQueue_;
    AscendC::GlobalTensor<half> xGm_;
    AscendC::GlobalTensor<half> yGm_;
};
}  // namespace

extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ReluTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReluTilingData, data, tiling);
    if (data.elementCount == 0) {
        return;
    }

    const uint64_t core = AscendC::GetBlockIdx();
    const bool hasExtraTile = core < data.coresWithExtraTile;
    const uint64_t precedingExtraTiles = hasExtraTile ? core : data.coresWithExtraTile;
    const uint64_t start = (core * data.tilesPerCore + precedingExtraTiles) * kTileElements;
    const uint64_t capacity = (data.tilesPerCore + hasExtraTile) * kTileElements;
    const uint64_t remaining = data.elementCount - start;
    const uint64_t count = remaining < capacity ? remaining : capacity;

    ReluKernel kernel;
    kernel.Init(x, y, start, count);
    kernel.Process();
}
