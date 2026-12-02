/**
 * @file add_custom.cpp
 * @brief Ascend C kernel for the `add_custom` operator.
 *
 * Operator semantics:  z = x + y   (element-wise addition)
 *   - x, y, z : 2-D tensors of shape [N2, N1]
 *   - data type : float16 (half)
 *   - format    : ND (NCHW / plain row-major 2-D)
 *
 * The host tiling flattens the 2-D tensor and splits the total element count
 * across the available AI cores. Every AI core handles its own contiguous
 * element range [base, base + count):
 *   1. copy a block of x / y from GM to UB,
 *   2. run the vector Add over that block,
 *   3. copy the result block from UB back to GM.
 * A trailing partial block (fewer than one 16-element vector) is handled by
 * copying only the remaining bytes and writing back only those bytes, so the
 * last element of the whole tensor is never read out of bounds.
 */
#include "kernel_operator.h"

using namespace AscendC;

// Tiling data shared with the host side.
// NOTE: field order and types MUST match ge::TilingData in
//       op_host/include/add_custom_tiling.h (the two structs are the same
//       binary layout, just declared in different translation units).
struct TilingData {
    uint32_t totalSize;      // total element count of the flattened tensor
    uint32_t blockNum;       // number of AI cores participating
    uint32_t perCoreCount;   // element count per core (multiple of VECTOR_SIZE)
    uint32_t lastCoreCount;  // element count assigned to the last core
};

extern "C" __global__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t tiling)
{
    TilingData tilingData{};
    GetTilingParam(tilingData, tiling);

    const uint32_t coreId = GetBlockIdx();
    const uint32_t coreNum = tilingData.blockNum;

    const uint32_t perCore = tilingData.perCoreCount;
    const uint32_t lastCount = tilingData.lastCoreCount;

    // This core's contiguous element range [base, base + count)
    const uint32_t base = coreId * perCore;
    const uint32_t count = (coreId == coreNum - 1) ? lastCount : perCore;

    // Vector constants: one vector == 16 half elements == 32 bytes.
    constexpr uint32_t VECTOR_SIZE = 16;   // half elements per vector block
    constexpr uint32_t BLOCK_VECTORS = 16; // vector blocks processed per iteration
    const uint32_t vecBytes = VECTOR_SIZE * static_cast<uint32_t>(sizeof(half)); // 32 B

    TPipe pipe;
    TQue<QuePosition::UBL1, BLOCK_VECTORS> xQue;
    TQue<QuePosition::UBL1, BLOCK_VECTORS> yQue;
    TQue<QuePosition::UBL1, BLOCK_VECTORS> zQue;
    xQue.InitBuffer(pipe, BLOCK_VECTORS, vecBytes);
    yQue.InitBuffer(pipe, BLOCK_VECTORS, vecBytes);
    zQue.InitBuffer(pipe, BLOCK_VECTORS, vecBytes);

    const GM_ADDR xBase = x + static_cast<uint32_t>(base * sizeof(half));
    const GM_ADDR yBase = y + static_cast<uint32_t>(base * sizeof(half));
    const GM_ADDR zBase = z + static_cast<uint32_t>(base * sizeof(half));

    uint32_t offset = 0;
    while (offset < count) {
        const uint32_t remain = count - offset;

        uint32_t vecNum = remain / VECTOR_SIZE; // full 32-byte vectors left
        if (vecNum > BLOCK_VECTORS) {
            vecNum = BLOCK_VECTORS;
        }

        uint32_t moveElems;
        if (vecNum == 0) {
            // only a partial vector (< 16 elements) remains -> one vector pass,
            // but only `remain` elements are actually copied / written back.
            moveElems = remain;
            vecNum = 1;
        } else {
            moveElems = vecNum * VECTOR_SIZE;
        }
        const uint32_t moveBytes = moveElems * static_cast<uint32_t>(sizeof(half));
        const uint32_t offBytes = offset * static_cast<uint32_t>(sizeof(half));

        // GM -> UB
        xQue.CopyIn(xBase + offBytes, moveBytes);
        yQue.CopyIn(yBase + offBytes, moveBytes);

        // vector add over `vecNum` 32-byte blocks
        AscendC::Add<half>(zQue, xQue, yQue, vecNum);

        // UB -> GM
        zQue.CopyOut(zBase + offBytes, moveBytes);

        offset += moveElems;
    }
}
