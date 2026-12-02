/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Kernel 侧实现（Ascend C）。
 *
 * 算子：z = x + y（逐元素加法）
 *   数据类型：float16（half）
 *   数据格式：ND
 *   形状：2 维 [N2, N1]
 *
 * 实现思路：
 *   1. Host 侧 tiling 给出：总元素数 blockDim、单 tile 元素数 tileLimit。
 *   2. Kernel 侧按 AI Core 均分：每核处理 perCore = ceil(blockDim / coreNum) 个元素，
 *      本核区间为 [coreId * perCore, min(coreId * perCore + perCore, blockDim))。
 *   3. 核内按 tileLimit 逐块处理：DataCopyIn x/y -> UB，Add 相加，DataCopyOut -> z。
 *
 * 注：本文件内 Tiling 结构必须与 op_host/add_custom_tiling.h 严格一致。
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {

// Tiling 数据（与 op_host/add_custom_tiling.h 保持一致）
struct AddCustomTilingData {
  int32_t blockDim;
  int32_t tileLimit;
  int32_t tileNum;
  int32_t tileOffset;
  int32_t basicBlockNum;
  int32_t basicBlockLimit;
};

__aicore__ inline int32_t Min32(int32_t a, int32_t b) { return a < b ? a : b; }

} // namespace

/**
 * @brief 处理单个 tile：x + y -> z
 *
 * @param xSrc   GlobalMemory 中本 tile 的 x 起始地址
 * @param ySrc   GlobalMemory 中本 tile 的 y 起始地址
 * @param zDst   GlobalMemory 中本 tile 的 z 起始地址
 * @param elems  本 tile 元素数
 * @param bytes  本 tile 字节数（elems * sizeof(half)）
 */
__aicore__ inline void AddOneTile(TPtr xSrc, TPtr ySrc, TPtr zDst,
                                  uint32_t elems, uint32_t bytes) {
  LocalTensor<half> xUb;
  LocalTensor<half> yUb;
  LocalTensor<half> zUb;
  xUb.AllocTensor<UB>(bytes);
  yUb.AllocTensor<UB>(bytes);
  zUb.AllocTensor<UB>(bytes);

  DataCopyIn(xUb, xSrc, elems);
  DataCopyIn(yUb, ySrc, elems);
  Add(zUb, xUb, yUb, elems);
  DataCopyOut(zDst, zUb, elems);

  xUb.FreeTensor<UB>();
  yUb.FreeTensor<UB>();
  zUb.FreeTensor<UB>();
}

/**
 * @brief 算子入口（函数名与算子名 add_custom 一致）
 *
 * @param x      输入 x [N2, N1]，float16
 * @param y      输入 y [N2, N1]，float16
 * @param z      输出 z [N2, N1]，float16
 * @param tiling tiling 数据
 */
extern "C" __aicore__ void add_custom(TPtr x, TPtr y, TPtr z, TPtr tiling) {
  const auto *td = GetTilingData<AddCustomTilingData>(tiling);
  const int32_t total = td->blockDim;
  const int32_t tileElems = td->tileLimit;
  if (total <= 0) {
    return;
  }

  // 本核区间：[start, end)
  const int32_t coreNum = static_cast<int32_t>(GetBlockNum());
  const int32_t coreId = static_cast<int32_t>(GetBlockIdx());
  const int32_t perCore = (total + coreNum - 1) / coreNum;
  const int32_t start = coreId * perCore;
  if (start >= total) {
    return;
  }
  const int32_t end = Min32(start + perCore, total);
  const int32_t len = end - start;

  // 逐 tile 处理
  int32_t done = 0;
  while (done < len) {
    const int32_t cur = Min32(tileElems, len - done);
    const uint32_t bytes = static_cast<uint32_t>(cur) * sizeof(half);
    const uint64_t base = static_cast<uint64_t>(start + done) * sizeof(half);
    TPtr xCur = x + base;
    TPtr yCur = y + base;
    TPtr zCur = z + base;
    AddOneTile(xCur, yCur, zCur, cur, bytes);
    done += cur;
  }
}
