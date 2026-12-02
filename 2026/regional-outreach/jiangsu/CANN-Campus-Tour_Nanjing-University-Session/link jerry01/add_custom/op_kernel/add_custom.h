#include "add_custom.h"
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, blockNum);
  TILING_DATA_FIELD_DEF(uint32_t, totalLen);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
}

namespace ascendc {
static __global__ __aicore__ void add_custom_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling) {
  GET_TILING_DATA(tiling_data, AddCustomTilingData);
  uint32_t blockIdx = block_idx();
  if (blockIdx >= tiling_data.blockNum) return;
  uint32_t eachLen = tiling_data.totalLen / tiling_data.blockNum;
  uint32_t offset = blockIdx * eachLen;
  Pipe pipe;
  pipe.InitBuffer(inQueueX, 1, eachLen * sizeof(half));
  pipe.InitBuffer(inQueueY, 1, eachLen * sizeof(half));
  pipe.InitBuffer(outQueueZ, 1, eachLen * sizeof(half));
  auto xLocal = inQueueX.AllocBuf<half>();
  auto yLocal = inQueueY.AllocBuf<half>();
  auto zLocal = outQueueZ.AllocBuf<half>();
  CopyIn(inQueueX, x + offset, eachLen);
  CopyIn(inQueueY, y + offset, eachLen);
  for (uint32_t i = 0; i < eachLen; i++) {
    zLocal[i] = xLocal[i] + yLocal[i];
  }
  CopyOut(outQueueZ, z + offset, eachLen);
}

__attribute__((used))
static __global__ __aicore__ void add_custom_kernel_fun(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling) {
  add_custom_kernel(x, y, z, tiling);
}
}