/*
 * add_custom.cc
 *
 * Ascend C kernel for the add_custom operator:  z = x + y
 *
 *   - inputs  x, y : 2D [N2, N1], float16, ND
 *   - output  z    : 2D [N2, N1], float16, ND
 *
 * Data flow (vector path, single AI core):
 *   GM(x,y) --CopyIn--> UB(x,y) --Add--> UB(z) --CopyOut--> GM(z)
 * The tensor is processed in tiles of `vectorTileSize` elements so the
 * working set always fits in the 256KB UB of one AI core.
 */
#include "kernel_operator.h"
#include "tiling/platform/platform_ascendc.h"

#include "add_custom_tiling.h"

using namespace AscendC;

extern "C" __global__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z) {
  // Tiling data computed on the host (see op_host/add_custom_tiling.cc).
  AddCustomTiling *tiling = GetTilingData<AddCustomTiling>();
  const uint32_t totalSize = tiling->totalSize;
  const uint32_t vectorTileSize = tiling->vectorTileSize;

  // Reserve three UB buffers (x, y, z), each able to hold vectorTileSize
  // fp16 elements.
  auto [ubXAddr, ubXSize] = GetUB<__half>(0);
  auto [ubYAddr, ubYSize] = GetUB<__half>(1);
  auto [ubZAddr, ubZSize] = GetUB<__half>(2);
  (void)ubXSize;
  (void)ubYSize;
  (void)ubZSize;

  // Typed global-memory pointers (element-wise address arithmetic).
  const __half *xGm = static_cast<const __half *>(x);
  const __half *yGm = static_cast<const __half *>(y);
  __half *zGm = static_cast<__half *>(z);

  // Process the tensor tile by tile.
  for (uint32_t offset = 0; offset < totalSize; offset += vectorTileSize) {
    uint32_t curSize = totalSize - offset;
    if (curSize > vectorTileSize) {
      curSize = vectorTileSize;
    }

    LocalTensor<__half> xLocal(ubXAddr, curSize);
    LocalTensor<__half> yLocal(ubYAddr, curSize);
    LocalTensor<__half> zLocal(ubZAddr, curSize);

    // GM -> UB
    CopyIn(xLocal, xGm + offset, curSize);
    CopyIn(yLocal, yGm + offset, curSize);

    // Vector computation: z = x + y
    Add(xLocal, yLocal, zLocal);

    // UB -> GM
    CopyOut(zGm + offset, zLocal, curSize);
  }
}
