#include "add_custom.h"

// 算子入口：z = x + y
// x/y/z 为 2 维张量 [N2, N1]，数据类型 float16，格式 ND
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tilingGm)
{
    // 从 GlobalMemory 中读取 host 下发的 tiling 信息
    AscendC::GlobalTensor<AddCustomTiling> tilingTensor;
    tilingTensor.SetGlobalBuffer((__gm__ AddCustomTiling *)tilingGm, 1);
    AddCustomTiling tiling = tilingTensor.GetValue(0);

    KernelAdd kernel;
    kernel.Init(x, y, z, tiling);
    kernel.Process();
}
