#include "add_custom_kernel.h"
#include "add_custom_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

namespace ascendc {
namespace add_custom {

__aicore__ inline void KernelAddCustom::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                              uint64_t totalNum, uint64_t perCoreNum,
                                              uint32_t blockNum, uint32_t coreIdx)
{
    xGm.SetGlobalBuffer((__half *)x, totalNum);
    yGm.SetGlobalBuffer((__half *)y, totalNum);
    zGm.SetGlobalBuffer((__half *)z, totalNum);

    if (coreIdx < blockNum) {
        uint64_t offset = coreIdx * perCoreNum;
        uint64_t actualNum = (offset + perCoreNum > totalNum) ? (totalNum - offset) : perCoreNum;

        xLocal.SetGlobalBuffer(xGm[offset, actualNum]);
        yLocal.SetGlobalBuffer(yGm[offset, actualNum]);
        zLocal.SetGlobalBuffer(zGm[offset, actualNum]);
        blockSize = actualNum;
    } else {
        blockSize = 0;
    }
}

__aicore__ inline void KernelAddCustom::Process()
{
    if (blockSize == 0) {
        return;
    }
    Compute();
}

__aicore__ inline void KernelAddCustom::Compute()
{
    Add(xLocal, yLocal, zLocal, blockSize);
}

}  // namespace add_custom
}  // namespace ascendc

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    optiling::AddCustomTilingData *tiling =
        (optiling::AddCustomTilingData *)GetTilingData();

    uint32_t coreIdx = GetCoreIdx();
    uint32_t blockNum = tiling->blockNum;

    KernelAddCustom kernel;
    kernel.Init(x, y, z, tiling->totalNum, tiling->perCoreNum, blockNum, coreIdx);
    kernel.Process();
}