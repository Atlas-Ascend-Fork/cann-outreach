/**
 * @file add_custom.cpp
 * @brief AddCustom AscendC 内核：z = x + y（逐元素加法）
 *
 * - 2 维 [N2, N1]，float16，ND，x/y/z 同形状（同形状约束在 tiling 中校验）；
 * - 数据按 2048 个 float16（4KB）一块从 GM 经 MTE2 加载到 UB，
 *   使用向量指令 Add 计算，再经 MTE3 写回 GM；
 * - 尾块长度不足 16 字节时改用 DataLoadPad 零填充加载（避免越界读），
 *   仅写回有效长度。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t BLOCK_ELEMS = 2048;
constexpr uint32_t FP16_BYTES = 2;
constexpr uint32_t BLOCK_BYTES = BLOCK_ELEMS * FP16_BYTES;

// 处理一个数据块；pad == true 表示尾块长度不是 16 字节整数倍，需零填充加载
static inline void ProcessBlock(TPipe &pipe,
                                TBuf<AscendC::TPosition::VECCALC> &inX,
                                TBuf<AscendC::TPosition::VECCALC> &inY,
                                TBuf<AscendC::TPosition::VECCALC> &outZ,
                                GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t offsetBytes, uint32_t validBytes, bool pad)
{
    const uint32_t loadBytes = pad ? BLOCK_BYTES : validBytes;

    pipe.InitBuffer(inX, loadBytes);
    pipe.InitBuffer(inY, loadBytes);
    pipe.InitBuffer(outZ, loadBytes);
    if (pad) {
        DataLoadPad(inX, x, offsetBytes, validBytes, BLOCK_BYTES);
        DataLoadPad(inY, y, offsetBytes, validBytes, BLOCK_BYTES);
    } else {
        DataLoad(inX, x, offsetBytes, validBytes);
        DataLoad(inY, y, offsetBytes, validBytes);
    }
    pipe.CommitBuffer(inX);
    pipe.CommitBuffer(inY);
    pipe.Wait(PIPE_MTE2);

    Add(outZ, inX, inY);
    pipe.Wait(PIPE_V);
    DataStore(z, outZ, offsetBytes, validBytes);
}

}  // namespace

extern "C" __global__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    AddCustomTilingData *tilingData = GetTilingData<AddCustomTilingData>();
    const int64_t totalBytes = tilingData->totalSize * (int64_t)FP16_BYTES;
    if (totalBytes <= 0) {
        return;
    }

    TPipe pipe;
    TBuf<AscendC::TPosition::VECCALC> inX;
    TBuf<AscendC::TPosition::VECCALC> inY;
    TBuf<AscendC::TPosition::VECCALC> outZ;

    int64_t start = 0;
    while (start + (int64_t)BLOCK_BYTES <= totalBytes) {
        ProcessBlock(pipe, inX, inY, outZ, x, y, z, (uint32_t)start, BLOCK_BYTES, false);
        start += BLOCK_BYTES;
    }
    if (start < totalBytes) {
        const uint32_t tailBytes = (uint32_t)(totalBytes - start);
        ProcessBlock(pipe, inX, inY, outZ, x, y, z, (uint32_t)start, tailBytes, tailBytes % 16 != 0);
    }
}
