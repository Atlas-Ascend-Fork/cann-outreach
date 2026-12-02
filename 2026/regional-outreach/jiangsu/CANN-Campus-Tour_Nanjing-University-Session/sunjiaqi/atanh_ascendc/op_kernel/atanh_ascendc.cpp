// ---------------------------------------------------------------------------
// atanh_ascendc.cpp
//
// AscendC kernel for the "atanh" operator (device code, runs on the AICore).
//
//   op name : atanh
//   inputs  : x  (float16, 4D [N4, N3, N2, N1], ND)
//   output  : y  (float16, 4D [N4, N3, N2, N1], ND)
//   math    : y = atanh(x) = 0.5 * (ln(1+x) - ln(1-x))
//
// The tiling function splits all float16 elements evenly across AICores.
// Each core copies its slice GM -> UB in chunks (blockDim elements each),
// computes atanh, and writes the result UB -> GM. A final tail handles the
// leftover elements.
// ---------------------------------------------------------------------------
#include "atanh_ascendc.h"
#include "atanh_tiling.h"

#include "kernel_operator.h"
#include "kernel_tiling.h"

using namespace AscendC;

// Kernel entry. The function name must match the kernel name declared in the
// operator registration (custom op config) for "atanh".
extern "C" __global__ void atanh_op(GM_ADDR x, GM_ADDR y) {
    // 1) Read this core's tiling data.
    AtanhTilingData tiling;
    GetTilingData(tiling);

    const uint32_t blockLen = tiling.blockDim;
    const uint32_t blockNum = tiling.blockNum;
    const uint32_t leftBlockLen = tiling.leftBlockLen;

    // This core's slice: element offset -> byte offset (float16 = 2 bytes).
    const uint64_t sliceBytes = static_cast<uint64_t>(tiling.dataOffset) * 2;
    GM_ADDR xGm = x + sliceBytes;
    GM_ADDR yGm = y + sliceBytes;

    // 2) Allocate UB tensors (each sized for one full chunk).
    LocalTensor<half> xLocal = AllocTensor<half>();
    LocalTensor<half> plusOne = AllocTensor<half>();
    LocalTensor<half> minusOne = AllocTensor<half>();
    LocalTensor<half> lnPlus = AllocTensor<half>();
    LocalTensor<half> lnMinus = AllocTensor<half>();
    LocalTensor<half> diff = AllocTensor<half>();
    LocalTensor<half> outLocal = AllocTensor<half>();

    // 3) Full chunks: GM -> UB -> atanh -> GM.
    for (uint32_t i = 0; i < blockNum; ++i) {
        const uint64_t off = static_cast<uint64_t>(i) * blockLen * 2;
        DataCopy(xLocal, xGm + off, blockLen);
        AtanhComputeBlock(xLocal, plusOne, minusOne, lnPlus, lnMinus, diff,
                          outLocal, blockLen);
        DataCopy(yGm + off, outLocal, blockLen);
    }

    // 4) Tail: leftover elements (< blockDim).
    if (leftBlockLen > 0) {
        const uint64_t off =
            static_cast<uint64_t>(blockNum * blockLen) * 2;
        DataCopy(xLocal, xGm + off, leftBlockLen);
        AtanhComputeBlock(xLocal, plusOne, minusOne, lnPlus, lnMinus, diff,
                          outLocal, leftBlockLen);
        DataCopy(yGm + off, outLocal, leftBlockLen);
    }
}
