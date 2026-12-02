/*!
 * \file add_custom_tiling.cpp
 * \brief Tiling kernel for the add_custom operator.
 *
 * Computes per-core tiling parameters from the input tensor shape.
 * x, y, z are 2-D float16 tensors of shape [N2, N1] (ND).
 *
 * Tiling strategy: flatten the tensor to 1-D and split into blocks
 * that fit in the L1 buffer.
 */

#include "tiling/tiling_base.h"
#include "tiling/tiling_data.h"
#include "tiling/tiling_key.h"
#include "tiling/tensor_desc.h"
#include <cstdint>
#include <algorithm>

#include "add_custom_tiling.h"

using namespace optiling;
using namespace optiling;

// Maximum elements per block: 32768 half = 64 KB (fits L1).
#define ADD_CUSTOM_BLOCK_SIZE 32768

extern "C" __global__ __aicore__ void add_custom_tiling(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    // Shape of input tensor x: [N2, N1]
    auto *xDesc = reinterpret_cast<const TensorDesc *>(x);
    uint32_t n2 = static_cast<uint32_t>(xDesc->GetShapeSize(0));
    uint32_t n1 = static_cast<uint32_t>(xDesc->GetShapeSize(1));
    uint32_t totalCount = n2 * n1;

    // Block count must be a multiple of 32 (vector unit alignment for half).
    uint32_t blockCount = std::min(ADD_CUSTOM_BLOCK_SIZE, totalCount);
    blockCount = (blockCount + 31u) / 32u * 32u;
    if (blockCount > totalCount) {
        blockCount = totalCount;
    }
    uint32_t totalBlockNum = (totalCount + blockCount - 1u) / blockCount;

    // Fill tiling data
    auto *tilingData = reinterpret_cast<AddCustomTilingData *>(tiling);
    tilingData->m_totalCount = totalCount;
    tilingData->m_blockCount = blockCount;
    tilingData->m_totalBlockNum = totalBlockNum;
}
