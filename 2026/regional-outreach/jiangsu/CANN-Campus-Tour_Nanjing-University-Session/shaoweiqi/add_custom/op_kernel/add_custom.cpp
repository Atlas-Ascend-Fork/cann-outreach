/**
 * @file add_custom.cpp
 * @brief add_custom 算子 AscendC 内核实现
 *
 * 功能: z = x + y (逐元素加法)
 * Shape: [N2, N1] 2 维; DataType: float16; Format: ND
 *
 * 内核设计:
 *   - 逐元素加法各元素相互独立, 将 2 维张量展平为一维处理;
 *   - tiling 数据仅传递总元素数 totalSize (由 Host 侧 tiling 计算);
 *   - 内核侧依据 GetBlockDim() / GetBlockIdx() 将 totalSize 均匀划分到各 AI Core,
 *     每个 Core 负责连续的一段 [coreStart, coreEnd);
 *   - 在每段内按固定块大小 MAX_BLOCK_SIZE 循环:
 *       DataCopy 搬运 x/y -> 本地缓存, Add 计算, DataCopy 写回 z。
 */

#include "kernel_operator.h"

using namespace AscendC;

namespace {
// 每个块搬运/计算的最大元素数 (float16)。
// 三个 TQue (x/y/z) 各占 MAX_BLOCK_SIZE * 2 字节, 需小于单核 UB 容量。
// 与 Host 侧 tiling 的划分约定保持一致。
constexpr uint32_t MAX_BLOCK_SIZE = 32768;
}  // namespace

/**
 * @brief 单核加法内核
 *
 * @param[in]  x   输入张量 x (GM)
 * @param[in]  y   输入张量 y (GM)
 * @param[out] z   输出张量 z (GM)
 * @param[in]  totalSize  张量总元素数
 */
__aicore__ inline void AddCustomKernel(const GMAddr &x,
                                       const GMAddr &y,
                                       GMAddr &z,
                                       uint32_t totalSize) {
  // 当前 AI Core 的编号与总核数
  const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
  const uint32_t coreNum = static_cast<uint32_t>(GetBlockDim());

  // 本核负责的处理区间 [coreStart, coreEnd)
  const uint32_t perCore = (totalSize + coreNum - 1) / coreNum;
  const uint32_t coreStart = coreIdx * perCore;
  if (coreStart >= totalSize) {
    return;  // 本核无数据 (totalSize 小于核数时)
  }
  uint32_t coreEnd = coreStart + perCore;
  if (coreEnd > totalSize) {
    coreEnd = totalSize;
  }

  // 初始化 pipe 与本地缓存队列
  TPipe pipe;
  TQue<QuePosition::VECCALC, 1> xBuf;
  TQue<QuePosition::VECCALC, 1> yBuf;
  TQue<QuePosition::VECCALC, 1> zBuf;
  xBuf.InitBuffer(pipe, MAX_BLOCK_SIZE);
  yBuf.InitBuffer(pipe, MAX_BLOCK_SIZE);
  zBuf.InitBuffer(pipe, MAX_BLOCK_SIZE);

  LocalTensor<DataType::HALF> xLocal = xBuf.AllocTensor<DataType::HALF>();
  LocalTensor<DataType::HALF> yLocal = yBuf.AllocTensor<DataType::HALF>();
  LocalTensor<DataType::HALF> zLocal = zBuf.AllocTensor<DataType::HALF>();

  // 在本核区间内按块循环处理
  uint32_t cur = coreStart;
  while (cur < coreEnd) {
    uint32_t size = coreEnd - cur;
    if (size > MAX_BLOCK_SIZE) {
      size = MAX_BLOCK_SIZE;
    }

    // 1) GM -> UB 搬运输入
    DataCopy(xBuf, x, size, cur);
    DataCopy(yBuf, y, size, cur);

    // 2) 向量计算 z = x + y
    Add(zLocal, xLocal, yLocal, size);

    // 3) UB -> GM 写回输出
    DataCopy(z, zBuf, size, cur);

    cur += size;
  }
}

/**
 * @brief 算子内核入口 (extern "C", 与算子名 add_custom 对应)
 *
 * @param[in]  x  输入张量 x
 * @param[in]  y  输入张量 y
 * @param[out] z  输出张量 z
 */
extern "C" __global__ __aicore__ void add_custom(GMAddr x, GMAddr y, GMAddr z) {
  // 读取 tiling 数据: [totalSize]
  uint32_t totalSize = 0;
  GetTiling().ReadData(x, y, z, &totalSize);

  AddCustomKernel(x, y, z, totalSize);
}
