/**
 * Gcd123 算子 Kernel 入口
 *
 * 入口签名：gcd123(self, other, out, tiling)
 *   - 前 3 个 GM_ADDR 依次对应 OpDef 中的输入 self、other 与输出 out；
 *   - 最后一个 GM_ADDR 为 Host 侧写入的 tiling 数据。
 */
#include "kernel_operator.h"

#include "gcd123.h"

using namespace AscendC;

extern "C" __global__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling) {
    Gcd123Kernel<float16_t> kernel;
    kernel.Init(self, other, out, tiling);
    kernel.Process();
}
