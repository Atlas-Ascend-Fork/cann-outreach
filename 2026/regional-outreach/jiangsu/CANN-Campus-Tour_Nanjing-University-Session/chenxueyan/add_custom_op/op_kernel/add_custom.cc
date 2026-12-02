#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

/**
 * @brief add_custom kernel：z = x + y（逐元素加，fp16）
 *
 * 单核处理：tiling 将元素总数切分为 blockNum 个 block，
 * 逐 block 完成 读 x -> 读 y -> MAdd 相加 -> 写 z。
 *
 * @param x      输入张量 x（全局内存）
 * @param y      输入张量 y（全局内存）
 * @param z      输出张量 z（全局内存）
 * @param tiling tiling 数据
 */
template <typename T>
__aicore__ inline void AddCustomKernel(const T *x, const T *y, T *z, const ge::AddCustomTilingData &tiling)
{
  TQue<QueMode::NORMAL> xQue;
  TQue<QueMode::NORMAL> yQue;
  TQue<QueMode::NORMAL> zQue;

  uint64_t offset = 0;
  for (uint32_t blockIdx = 0; blockIdx < tiling.blockNum; ++blockIdx) {
    // 最后一个 block 长度可能不足 blockDim
    uint64_t curLen = (blockIdx == tiling.blockNum - 1) ? tiling.blockDimLastBlock : tiling.blockDim;

    InitQue<MemType::A>(xQue, x + offset, curLen);
    InitQue<MemType::A>(yQue, y + offset, curLen);
    InitQue<MemType::A>(zQue, z + offset, curLen);

    for (uint64_t i = 0; i < curLen; ++i) {
      T xv = xQue.Read<T>();
      T yv = yQue.Read<T>();
      T zv;
      MAdd<T, T, T, T>(zv, xv, yv);
      zQue.Write<T>(zv);
    }
    offset += curLen;
  }
}

extern "C" __global__ void add_custom(__gm__ half *x, __gm__ half *y, __gm__ half *z)
{
  ge::AddCustomTilingData tiling;
  GET_TILING_DATA(tiling, 0);

  AddCustomKernel<half>(GM_ADDR(gm, x), GM_ADDR(gm, y), GM_ADDR(gm, z), tiling);
}
