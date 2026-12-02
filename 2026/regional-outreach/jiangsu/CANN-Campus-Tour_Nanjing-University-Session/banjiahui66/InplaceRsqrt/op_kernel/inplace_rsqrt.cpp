/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * InplaceRsqrt kernel (AscendC, Da Vinci architecture).
 *
 * Computes y = 1 / sqrt(x) element-wise IN PLACE: the input tensor `self`
 * (LocalTensor<half>) is read from GM, transformed with the vector rsqrt
 * instruction, and written back over the same GM region. No separate output
 * tensor is produced.
 *
 * Design points
 *  - Data type : FP16 (half)
 *  - Shape     : 4-D [N4, N3, N2, N1], format ND (element-wise op, layout agnostic)
 *  - Vectorised: bulk GM<->UB DataCopy + a single vector Vrsqrt per block;
 *                there is NO per-element scalar loop. The only loop iterates
 *                over UB blocks, which is the standard vectorised pattern.
 *  - In-place  : each block is fully read into UB before it is written back,
 *                and each AI core owns a disjoint element range, so there is no
 *                data race and no temporary output tensor.
 */
#include "kernel_operator.h"

#include "tiling.h"  // TilingInplaceRsqrt (shared with op_host)

using namespace AscendC;

/**
 * Kernel body.
 *
 * @param self   LocalTensor view of the (single) input/output tensor in GM.
 * @param tiling tiling data programmed by the host.
 */
template <typename T>
__aicore__ inline void InplaceRsqrtKernel(LocalTensor<T> &self, const TilingInplaceRsqrt &tiling)
{
    // ---- 1. Resolve this core's element range -----------------------------
    // The tensor is split evenly across blockDim cores; the first
    // (totalElements % blockDim) cores take one extra element.
    const int32_t blockDim = tiling.blockDim;
    const int32_t blockIdx = GetBlockIdx();  // current AI core index
    const int64_t total    = tiling.totalElements;

    const int64_t perCore   = total / blockDim;
    const int64_t remainder = total % blockDim;
    const int64_t coreStart = (int64_t)blockIdx * perCore +
                              ((blockIdx < remainder) ? blockIdx : remainder);
    const int64_t coreCount = perCore + ((blockIdx < remainder) ? 1 : 0);
    if (coreCount <= 0) {
        return;  // this core is not assigned any element
    }

    // ---- 2. Allocate UB buffers and pipe ----------------------------------
    // One in-buffer and one out-buffer; reused for every block.
    TPipe pipe;
    TBuf<T> inBuf(pipe);
    TBuf<T> outBuf(pipe);
    pipe.InitBuffer(inBuf, tiling.blockLen);
    pipe.InitBuffer(outBuf, tiling.blockLen);

    // ---- 3. Block loop: GM -> UB -> Vrsqrt -> GM (in place) ---------------
    // The offset below is expressed in elements relative to the GM tensor
    // `self`, which is what DataCopy expects on the GM side in both
    // directions (read: offset into source; write: offset into destination).
    const int64_t numBlocks = (coreCount + tiling.blockLen - 1) / tiling.blockLen;
    for (int64_t blockIdx = 0; blockIdx < numBlocks; ++blockIdx) {
        const int64_t base   = blockIdx * tiling.blockLen;
        const int64_t remain = coreCount - base;
        const int64_t len    = (remain < tiling.blockLen) ? remain : tiling.blockLen;
        const int64_t offset = coreStart + base;  // global element offset

        DataCopy(inBuf, self, len, offset);   // GM -> UB
        // Vector instruction: out = 1 / sqrt(in).
        Vrsqrt(outBuf, inBuf, len);
        // If your CANN build does not expose Vrsqrt, the equivalent vectorised
        // form is:   Sqrt(tmp, inBuf, len); Reciprocal(outBuf, tmp, len);
        DataCopy(self, outBuf, len, offset);  // UB -> GM (in-place overwrite)
    }
}

/**
 * Kernel entry point. The C symbol name must match the kernel name declared in
 * the operator definition (op_host/op_def/inplace_rsqrt_def.yaml).
 */
extern "C" __aicore__ void InplaceRsqrt(GM_ADDR self)
{
    // ---- Read the tiling data programmed by the host ----------------------
    TilingInplaceRsqrt tiling{};
    ASCEND32_S tilingData[64];  // 256 bytes, comfortably covers the 24-byte struct
    GetTilingData(tilingData, sizeof(tiling));
    (void)memcpy(&tiling, tilingData, sizeof(tiling));

    // ---- Build the self tensor over the whole input -----------------------
    // The per-core range is resolved inside InplaceRsqrtKernel, so here we
    // simply expose the full element count to the kernel.
    LocalTensor<half> selfTensor;
    selfTensor.Init(self, tiling.totalElements);

    InplaceRsqrtKernel(selfTensor, tiling);
}
