/**
 * InplaceRsqrt 算子 Kernel 侧实现（AscendC）
 *
 * 功能：对 4 维 float16（ND）张量 self 原位计算 1/sqrt(x)，结果直接写回 self 的
 *       Global Memory，覆盖原输入。
 *
 * 实现要点：
 *   - 全程使用 AscendC 向量接口：CopyIn（Global -> Local）、Rsqrt（内部走 vrsqrt
 *     向量指令）、CopyOut（Local -> Global），按数据块批量向量化处理；
 *   - 不使用逐元素标量循环；
 *   - 多核并行：按 GetBlockIdx() / GetBlockNum() 对数据块分片；
 *   - 原位写回：CopyOut 的目的地址即输入 self 的同一段 Global Memory。
 */

#include "kernel_operator.h"

#include "inplace_rsqrt_tiling.h"

using namespace AscendC;

extern "C" __global__ void inplace_rsqrt(GM_ADDR self) {
  TBuf<UBE> tBuf;
  InplaceRsqrtTilingData tiling;
  AUTOCast(tiling, TILING_KEY_NAME);

  const uint32_t total = tiling.total;
  const uint32_t blockNum = tiling.blockNum;
  const uint32_t blockSize = tiling.blockSize;
  const uint32_t elemSize = sizeof(half16);  // float16: 2 字节

  for (uint32_t b = GetBlockIdx(); b < blockNum; b += GetBlockNum()) {
    const uint32_t base = b * blockSize;
    // 末尾数据块可能不满块
    const uint32_t count = (base + blockSize <= total) ? blockSize : (total - base);

    // Local Tensor：UB 中申请一块缓冲区
    AscendC::Tensor<half16> xLocal(tBuf.Get<void>(), blockSize);

    // 1) Global Memory -> Unified Buffer（向量化搬运）
    AscendC::CopyIn(xLocal, self + base * elemSize, count);

    // 2) 向量指令计算 x = 1/sqrt(x)（对 xLocal 原地计算）
    AscendC::Rsqrt(xLocal, xLocal, count);

    // 3) Unified Buffer -> Global Memory：直接写回 self，实现原位覆盖
    AscendC::CopyOut(self + base * elemSize, xLocal, count);
  }
}
