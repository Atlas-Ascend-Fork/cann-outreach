// ---------------------------------------------------------------------------
// atanh_tiling.cpp
//
// CPU-side tiling for the "atanh" operator. The CANN runtime invokes
// AtanhTilingFunc once per AICore (coreIdx = 0 .. coreNum-1); each call fills
// the per-core tiling data that the kernel consumes.
//
// NOTE: The exact entry signature of a custom-op tiling function is generated
// by CANN from the operator definition (op proto / custom op config). The
// signature below is the common element-wise form. If your CANN version
// generates a different wrapper (e.g. passing TensorDesc structs instead of
// raw shapes), keep the body logic unchanged and only adapt the parameters.
// ---------------------------------------------------------------------------
#include "atanh_tiling.h"

#include <cstdint>

// Elements per DataCopy chunk: 128 float16 = 256 bytes. A multiple of the
// 16-element vector block; comfortably fits in UB (Unified Buffer).
static const uint32_t kBlockLen = 128;

extern "C" void AtanhTilingFunc(AtanhTilingData *tiling,
                                const uint32_t *inputShape,   // 4D: [N4,N3,N2,N1]
                                const uint32_t inputShapeLen, // == 4
                                const uint32_t coreNum,
                                const uint32_t coreIdx) {
    // Total number of float16 elements. ND format is row-major, so an
    // element-wise op only needs the element count (product of all dims).
    uint32_t totalLen = 1;
    for (uint32_t i = 0; i < inputShapeLen; ++i) {
        totalLen *= inputShape[i];
    }

    // Split totalLen evenly across cores; the first `remainder` cores take
    // one extra element so no element is left over.
    uint32_t baseLen = (coreNum > 0) ? (totalLen / coreNum) : totalLen;
    uint32_t remainder = (coreNum > 0) ? (totalLen % coreNum) : 0;

    // Element count and starting offset for this core.
    uint32_t coreLen = baseLen + ((coreIdx < remainder) ? 1 : 0);
    uint32_t dataOffset =
        coreIdx * baseLen + ((coreIdx < remainder) ? coreIdx : remainder);

    tiling->blockDim = kBlockLen;
    tiling->coreNum = coreNum;
    tiling->blockNum = coreLen / kBlockLen;
    tiling->leftBlockLen = coreLen % kBlockLen;
    tiling->dataOffset = dataOffset;
    tiling->reserve = 0;
}
