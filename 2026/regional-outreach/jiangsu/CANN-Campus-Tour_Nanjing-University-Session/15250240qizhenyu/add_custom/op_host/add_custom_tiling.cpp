// ---------------------------------------------------------------------------
// add_custom_tiling.cpp
//
// Host-side tiling implementation for the AddCustom operator.
//
// The data is a 2-D [N2, N1] fp16 tensor. The total element count is split
// into fixed-size vector blocks; each block covers a whole number of 32-element
// fp16 vectors (64 bytes), so every block boundary is vector-aligned. The
// resulting block count tells the AICore how to partition the work, and the
// kernel uses GetBlockIdx() to pick up its share.
// ---------------------------------------------------------------------------
#include "add_custom_tiling.h"

#include <cstdint>

#include "register/op_def.h"

using namespace register;
using namespace add_custom;

/**
 * @brief Compute the tiling for AddCustom.
 *
 * @param opDesc     Operator description (provides the input/output shapes).
 * @param context    Graph context (unused here).
 * @param tilingKey  Tiling key (unused here).
 * @param tilingData Pointer to the tiling buffer to fill in.
 * @return TE_RET_CODE::TE_SUCCESS on success, TE_RET_CODE::TE_BADARGS otherwise.
 */
TE_RET_CODE AddCustomTiling(GEOpDesc *opDesc, GEContext *context, uint64_t tilingKey,
                            TilingData *tilingData) {
  (void)context;
  (void)tilingKey;

  if (opDesc == nullptr || tilingData == nullptr) {
    return TE_RET_CODE::TE_BADARGS;
  }

  auto *tiling = static_cast<AddCustomTiling *>(tilingData);
  AddCustomTilingData &td = tiling->addCustomTilingData;

  // The output shape is the 2-D [N2, N1] shape.
  const gert::Shape &shape = opDesc->GetOutputShape(0);
  const auto &dims = shape.GetDims();
  if (dims.size() != 2) {
    return TE_RET_CODE::TE_BADARGS;
  }

  const uint64_t totalElem = static_cast<uint64_t>(dims[0]) * static_cast<uint64_t>(dims[1]);
  if (totalElem == 0) {
    return TE_RET_CODE::TE_BADARGS;
  }

  // One vector carries 32 fp16 elements (64 bytes).
  constexpr uint32_t kElemPerVec = 32;
  const uint64_t vecNum = (totalElem + kElemPerVec - 1) / kElemPerVec;

  // Each block processes a fixed number of vectors (4 vectors = 128 elements).
  constexpr uint32_t kVecPerBlock = 4;
  uint32_t blockNum = static_cast<uint32_t>((vecNum + kVecPerBlock - 1) / kVecPerBlock);
  if (blockNum == 0) {
    blockNum = 1;
  }
  const uint32_t blockDim = kVecPerBlock * kElemPerVec;

  td.totalElem = static_cast<uint32_t>(totalElem);
  td.blockDim = blockDim;
  td.blockNum = blockNum;

  // Set up the pipe so the kernel can mirror the buffer configuration.
  tiling->InitPipe();
  td.pipe = &tiling->pipe;

  return TE_RET_CODE::TE_SUCCESS;
}
