/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * atanh AscendC kernel.
 *
 * Computes the element-wise inverse hyperbolic tangent on a 4-D ND float16
 * tensor:
 *
 *     atanh(x) = 0.5 * ln((1 + x) / (1 - x))
 *
 * The expression is realized with basic AscendC vector compute primitives
 * (Add / Sub / Div / Log / Mul) so it does not depend on a native atanh
 * instruction. The 4-D ND tensor is flattened to a 1-D element stream and
 * processed in fixed-size blocks that are distributed across AICores.
 */
#include "kernel_operator.h"

using namespace AscendC;

/**
 * Tiling data passed from host to kernel.
 *
 * NOTE: field order and types must stay byte-identical to
 * `AtanhTilingData` in op_host/include/atanh_tiling.h.
 */
struct TilingData {
    uint32_t blockDim[4]; ///< Shape of the 4-D input [n4, n3, n2, n1]
    uint32_t calLength;   ///< Total number of elements to compute
    uint32_t blockSize;   ///< Number of elements processed per block
    uint32_t blockNum;    ///< Total number of blocks
};

/**
 * Fill a local (UB) buffer with a float16 constant value.
 *
 * @param[out] buf  local buffer to fill
 * @param[in]  val  constant value to fill with
 * @param[in]  len  number of elements to fill
 */
__aicore__ inline void FillFloat16Constant(LocalTensor<float16> &buf, float val, int64_t len)
{
    float16 v = static_cast<float16>(val);
    float16 *p = buf.Get();
    for (int64_t i = 0; i < len; ++i) {
        p[i] = v;
    }
}

/**
 * atanh kernel entry.
 *
 * @param[in]  x      input tensor in GM (float16, 4-D ND)
 * @param[out] y      output tensor in GM (float16, 4-D ND)
 * @param[in]  tiling tiling data in GM (serialized `TilingData`)
 */
extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    // 1. Parse the tiling data.
    TilingData tilingData;
    uint32_t tilingSize = static_cast<uint32_t>(sizeof(TilingData));
    (void)memsetS(&tilingData, 0, tilingSize);
    (void)memcpyS(&tilingData, tiling, tilingSize);

    // 2. Query the current core id and the total core count.
    int64_t coreId = GetCoreId();
    int64_t coreCount = GetBlockNum();
    if (coreCount <= 0) {
        coreCount = 1;
    }

    const uint32_t blockSize = tilingData.blockSize;

    // 3. Allocate local (UB) buffers once for the maximum block size.
    //    xBuf    : input block
    //    aBuf    : (1 + x), then reused for (1+x)/(1-x), then ln(...)
    //    bBuf    : (1 - x)
    //    oneBuf  : constant 1.0
    //    halfBuf : constant 0.5
    //    yBuf    : output block
    // 6 buffers * blockSize * sizeof(float16) = 6 * 8192 * 2B = 96KB, which
    // fits within the 256KB unified buffer with head-room.
    LocalTensor<float16> xBuf;
    LocalTensor<float16> aBuf;
    LocalTensor<float16> bBuf;
    LocalTensor<float16> oneBuf;
    LocalTensor<float16> halfBuf;
    LocalTensor<float16> yBuf;
    xBuf.Alloc(blockSize);
    aBuf.Alloc(blockSize);
    bBuf.Alloc(blockSize);
    oneBuf.Alloc(blockSize);
    halfBuf.Alloc(blockSize);
    yBuf.Alloc(blockSize);

    // 4. Pre-fill the constant buffers (1.0 and 0.5).
    FillFloat16Constant(oneBuf, 1.0f, blockSize);
    FillFloat16Constant(halfBuf, 0.5f, blockSize);

    // 5. Process the blocks assigned to this core: coreId, coreId+coreCount, ...
    for (uint32_t blockId = static_cast<uint32_t>(coreId); blockId < tilingData.blockNum;
         blockId += static_cast<uint32_t>(coreCount)) {
        // 5.0 Data range of this block within the flattened tensor.
        int64_t startOffset = static_cast<int64_t>(blockId) * blockSize;
        int64_t curLen = static_cast<int64_t>(tilingData.calLength) - startOffset;
        if (curLen > static_cast<int64_t>(blockSize)) {
            curLen = blockSize;
        }

        // GM pointers of this block (element offset converted to bytes).
        GM_ADDR gmX = (GM_ADDR)((char *)x + startOffset * sizeof(float16));
        GM_ADDR gmY = (GM_ADDR)((char *)y + startOffset * sizeof(float16));

        // 5.1 Copy the input block from GM to UB.
        DataCopy(xBuf, gmX, curLen);

        // 5.2 Compute atanh(x) = 0.5 * ln((1 + x) / (1 - x)).
        Add(aBuf, oneBuf, xBuf, curLen);  // aBuf = 1 + x
        Sub(bBuf, oneBuf, xBuf, curLen);  // bBuf = 1 - x
        Div(aBuf, aBuf, bBuf, curLen);    // aBuf = (1 + x) / (1 - x)
        Log(aBuf, aBuf, curLen);          // aBuf = ln((1 + x) / (1 - x))
        Mul(yBuf, halfBuf, aBuf, curLen); // yBuf = 0.5 * ln((1 + x) / (1 - x))

        // 5.3 Copy the output block from UB to GM.
        DataCopy(gmY, yBuf, curLen);
    }

    // 6. Free the local buffers.
    xBuf.Free();
    aBuf.Free();
    bBuf.Free();
    oneBuf.Free();
    halfBuf.Free();
    yBuf.Free();
}
