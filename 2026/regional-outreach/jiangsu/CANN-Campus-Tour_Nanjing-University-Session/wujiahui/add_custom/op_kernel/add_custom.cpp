// =============================================================================
// add_custom 算子 kernel 侧实现（Ascend C / 向量编程）
//
//   功能 : z = x + y（逐元素加法）
//   shape: 2D [N2, N1]
//   类型 : float16 (half)
//   格式 : ND（一维展开处理）
//
// 实现要点：
//   1. 多核切分：host 侧 SetBlockDim(coreNum)，kernel 侧 GetBlockNum() 得到核数、
//      GetBlockIdx() 得到当前核编号。每个核负责一段连续的 perCore 个元素，
//      最后一个核处理剩余（尾数）部分，保证任意 shape 都正确。
//   2. 分块搬运：UB 无法容纳整个张量，因此按 TILE（16 的整数倍）分块进行
//      "GM -> UB -> 计算 -> UB -> GM" 的搬运-计算循环。
//   3. 计算：主体（16 对齐）用矢量加法 AscendC::Add，不足 16 的尾数用标量循环，
//      从而对任意长度都正确。
//
// 入口函数参数顺序固定为：输入、输出、workspace、tiling（不可调整）。
// =============================================================================

#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

// 单次搬运/计算的分块大小（元素个数）。必须是 16 的整数倍（half 向量宽度为 16）。
// 可按 UB 大小与性能调整，此处取 512（每个 buffer 约 1KB，三个 buffer 共 3KB）。
static constexpr uint32_t TILE = 512;

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling) {
  // 解析 host 侧写入的 Tiling 数据
  GET_TILING_DATA(tilingData, tiling);
  const uint32_t totalLength = tilingData.totalLength;  // 总元素数 N2*N1

  // 多核切分
  const uint32_t coreNum = GetBlockNum();   // 核数（host 侧 SetBlockDim 设置）
  const uint32_t blockIdx = GetBlockIdx();  // 当前核编号 [0, coreNum)
  if (coreNum == 0) {
    return;
  }

  // 每核负责 perCore 个元素（向上取整），最后一个核只处理剩余部分
  const uint32_t perCore = (totalLength + coreNum - 1) / coreNum;
  const uint32_t coreStart = blockIdx * perCore;
  if (coreStart >= totalLength) {
    return;  // 本核没有数据（尾核数少于实际核数时出现）
  }
  const uint32_t coreLen =
      (coreStart + perCore > totalLength) ? (totalLength - coreStart) : perCore;

  // 本地（UB）缓冲区
  __shared__ __align__(32) half bufX[TILE];
  __shared__ __align__(32) half bufY[TILE];
  __shared__ __align__(32) half bufZ[TILE];
  LocalTensor<half> localX;
  LocalTensor<half> localY;
  LocalTensor<half> localZ;
  localX.Init(bufX, TILE);
  localY.Init(bufY, TILE);
  localZ.Init(bufZ, TILE);

  // 全局（GM）缓冲区，指向本核负责的范围 [coreStart, coreStart + coreLen)
  GlobalTensor<half> xGm;
  GlobalTensor<half> yGm;
  GlobalTensor<half> zGm;
  xGm.SetGlobalBuffer(static_cast<__gm__ half *>(x) + coreStart, coreLen);
  yGm.SetGlobalBuffer(static_cast<__gm__ half *>(y) + coreStart, coreLen);
  zGm.SetGlobalBuffer(static_cast<__gm__ half *>(z) + coreStart, coreLen);

  // 分块处理本核的数据
  for (uint32_t off = 0; off < coreLen; off += TILE) {
    const uint32_t len = (coreLen - off >= TILE) ? TILE : (coreLen - off);

    // 1) GM -> UB 搬入
    DataCopy(localX, xGm[off], len);
    DataCopy(localY, yGm[off], len);

    // 2) 计算 z = x + y
    const uint32_t main = (len / 16) * 16;  // 16 对齐的主体长度
    if (main > 0) {
      Add(localZ, localX, localY, main);  // 矢量加法
    }
    for (uint32_t i = main; i < len; ++i) {  // 不足 16 个元素的尾数，标量处理
      localZ[i] = localX[i] + localY[i];
    }

    // 3) UB -> GM 搬出
    DataCopy(zGm[off], localZ, len);
  }
}
