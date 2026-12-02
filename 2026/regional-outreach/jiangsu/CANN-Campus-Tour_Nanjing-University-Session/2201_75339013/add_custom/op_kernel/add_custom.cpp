#include "kernel_operator.h"
#include "add_custom_tiling.h"

namespace {

constexpr uint32_t TILE_ELEMENTS = 1024;
using namespace AscendC;

class KernelAdd {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint64_t start, uint32_t count)
    {
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + start, count);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + start, count);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) + start, count);
        pipe.InitBuffer(inQueueX, 1, TILE_ELEMENTS * sizeof(half));
        pipe.InitBuffer(inQueueY, 1, TILE_ELEMENTS * sizeof(half));
        pipe.InitBuffer(outQueue, 1, TILE_ELEMENTS * sizeof(half));
    }

    __aicore__ inline void Process(uint32_t count)
    {
        uint32_t offset = 0;
        while (offset < count) {
            const uint32_t remaining = count - offset;
            const uint32_t elements = remaining < TILE_ELEMENTS ? remaining : TILE_ELEMENTS;
            CopyIn(offset, elements);
            Compute(elements);
            CopyOut(offset, elements);
            offset += elements;
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t elements)
    {
        auto xLocal = inQueueX.AllocTensor<half>();
        auto yLocal = inQueueY.AllocTensor<half>();
        const uint32_t tail = elements % ADD_CUSTOM_GROUP_SIZE;
        if (tail == 0) {
            DataCopy(xLocal, xGm[offset], elements);
            DataCopy(yLocal, yGm[offset], elements);
        } else {
            const DataCopyExtParams transfer{1, elements * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
            const DataCopyPadExtParams<half> padding{true, 0, static_cast<uint8_t>(ADD_CUSTOM_GROUP_SIZE - tail), 0};
            DataCopyPad(xLocal, xGm[offset], transfer, padding);
            DataCopyPad(yLocal, yGm[offset], transfer, padding);
        }
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t elements)
    {
        auto xLocal = inQueueX.DeQue<half>();
        auto yLocal = inQueueY.DeQue<half>();
        auto zLocal = outQueue.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, static_cast<int32_t>(elements));
        outQueue.EnQue(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t elements)
    {
        auto zLocal = outQueue.DeQue<half>();
        if (elements % ADD_CUSTOM_GROUP_SIZE == 0) {
            DataCopy(zGm[offset], zLocal, elements);
        } else {
            const DataCopyExtParams transfer{1, elements * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
            DataCopyPad(zGm[offset], zLocal, transfer);
        }
        outQueue.FreeTensor(zLocal);
    }

    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQueueX;
    TQue<TPosition::VECIN, 1> inQueueY;
    TQue<TPosition::VECOUT, 1> outQueue;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
};

} // namespace

extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(params, tiling);
    if (params.totalElements == 0) {
        return;
    }

    // All cores read the same tiling parameters and derive their own disjoint ranges.
    const uint32_t core = AscendC::GetBlockIdx();
    const uint32_t fullGroups = params.totalElements / ADD_CUSTOM_GROUP_SIZE;
    const uint32_t groups = fullGroups + (params.totalElements % ADD_CUSTOM_GROUP_SIZE != 0);
    const uint32_t groupsPerCore = groups / params.blockCount;
    const uint32_t extraGroups = groups % params.blockCount;
    const uint32_t precedingExtras = core < extraGroups ? core : extraGroups;
    const uint32_t coreGroups = groupsPerCore + (core < extraGroups ? 1U : 0U);
    const uint64_t start = static_cast<uint64_t>(core * groupsPerCore + precedingExtras) * ADD_CUSTOM_GROUP_SIZE;
    const uint64_t groupElements = static_cast<uint64_t>(coreGroups) * ADD_CUSTOM_GROUP_SIZE;
    const uint64_t remaining = params.totalElements - start;
    const auto count = static_cast<uint32_t>(groupElements < remaining ? groupElements : remaining);

    KernelAdd op;
    op.Init(x, y, z, start, count);
    op.Process(count);
}
