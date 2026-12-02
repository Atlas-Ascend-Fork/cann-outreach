#include "add_custom.h"
#include "add_custom_defines.h"

namespace ge {

void AddCustomTiling(AddCustomTilingData &tiling, const Tensor &x, const Tensor &y, Tensor &z)
{
  // fp16 每元素 2 字节；逐元素加按一维元素流处理
  uint64_t totalElements = x.GetSizeInBytes() / ADD_CUSTOM_ELEM_BYTES;

  if (totalElements == 0) {
    tiling.blockDim = 1;
    tiling.blockNum = 0;
    tiling.blockDimLastBlock = 0;
    return;
  }

  // 前 blockNum-1 个 block 各处理 blockDim 个元素，最后一个 block 处理剩余部分
  tiling.blockDim = (totalElements < ADD_CUSTOM_MAX_BLK_LEN) ? totalElements : ADD_CUSTOM_MAX_BLK_LEN;
  tiling.blockNum = totalElements / tiling.blockDim;
  if (totalElements % tiling.blockDim != 0) {
    tiling.blockNum += 1;
    tiling.blockDimLastBlock = totalElements % tiling.blockDim;
  } else {
    tiling.blockDimLastBlock = tiling.blockDim;
  }
}

}  // namespace ge
