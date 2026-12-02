// ---------------------------------------------------------------------------
// add_custom.cpp
//
// Ascend C kernel implementation for the AddCustom operator: z = x + y.
//
// Strategy
// --------
// The host tiling splits the 2-D [N2, N1] fp16 tensor into fixed-size blocks
// (blockDim elements each, blockDim being a whole multiple of the 32-element
// fp16 vector). Each AICore picks up the blocks assigned to it via
// GetBlockIdx(), copies whole vectors from global memory (GM) into the unified
// buffer (UB), adds them on the vector unit, and writes the result back to GM.
// A per-block tail (fewer than 32 elements) is handled separately.
// ---------------------------------------------------------------------------
#include "add_custom.h"

#include "add_custom_tiling.h"

using namespace AscendC;

extern "C" __aicore__ inline void AddCustom(__gm__ half *x, __gm__ half *y, __gm__ half *z) {
  // 1. Read the tiling data produced by the host.
  add_custom::AddCustomTiling tiling;
  GetTiling().ReadTilingPara<add_custom::AddCustomTiling>(&tiling);
  const add_custom::AddCustomTilingData &td = tiling.addCustomTilingData;

  // 2. Determine this AICore's element range.
  const uint32_t blockIdx = GetBlockIdx();
  const uint32_t start = blockIdx * td.blockDim;
  uint32_t curElem = td.totalElem - start;
  if (curElem > td.blockDim) {
    curElem = td.blockDim;
  }

  // 3. Set up the pipe and local (UB) buffers. One vector = 32 fp16 elements.
  constexpr uint32_t kElemPerVec = 32;
  TPipe pipe;
  pipe.InitBuffer();
  LocalTensor<half> xUb = pipe.GetLocalTensor<half, MemType::LocalUb>();
  LocalTensor<half> yUb = pipe.GetLocalTensor<half, MemType::LocalUb>();
  LocalTensor<half> zUb = pipe.GetLocalTensor<half, MemType::LocalUb>();

  // 4. Split this block into whole vectors plus a (possibly empty) tail.
  const uint32_t vecNum = curElem / kElemPerVec;
  const uint32_t tailElem = curElem % kElemPerVec;

  // 5. Whole-vector loop: GM -> UB -> Add -> GM.
  for (uint32_t i = 0; i < vecNum; ++i) {
    const uint32_t offset = start + i * kElemPerVec;
    Tensor<half> xView(x + offset);
    Tensor<half> yView(y + offset);
    Tensor<half> zView(z + offset);

    pipe.ClearBuffer();
    DataCopy(xUb, xView, kElemPerVec);
    DataCopy(yUb, yView, kElemPerVec);
    Add(zUb, xUb, yUb, kElemPerVec);
    DataCopy(zView, zUb, kElemPerVec);
    pipe.CommitBuffer();
  }

  // 6. Tail: fewer than one vector (only if the block is not vector-aligned).
  if (tailElem > 0) {
    const uint32_t offset = start + vecNum * kElemPerVec;
    Tensor<half> xView(x + offset);
    Tensor<half> yView(y + offset);
    Tensor<half> zView(z + offset);

    pipe.ClearBuffer();
    DataCopy(xUb, xView, tailElem);
    DataCopy(yUb, yView, tailElem);
    Add(zUb, xUb, yUb, tailElem);
    DataCopy(zView, zUb, tailElem);
    pipe.CommitBuffer();
  }
}
