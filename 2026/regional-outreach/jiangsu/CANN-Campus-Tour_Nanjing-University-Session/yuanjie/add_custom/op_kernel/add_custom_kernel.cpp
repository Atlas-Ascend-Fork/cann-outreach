/**
 * @file add_custom_kernel.cpp
 * @brief add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 功能：逐元素加法 z = x + y
 *   输入 x, y —— 2 维 [N2, N1]，float16，ND 格式
 *   输出 z   —— 2 维 [N2, N1]，float16，ND 格式
 *
 * 实现思路：
 *   1. 从 tiling 读取 totalLen / perCoreLen；
 *   2. 每个 AI Core 通过 GetBlockIdx() 拿到自己的数据分片；
 *   3. 以向量粒度（32 个 fp16 元素 = 64 字节）循环：
 *        GM -> L1（CopyIn）-> 向量 Add -> L1 -> GM（CopyOut）。
 */
#include "kernel_operator.h"

#include "add_custom_tiling.h"

namespace {
/// 向量单元一次处理的数据量（fp16 元素个数）。
/// 32 个 fp16 = 64 字节，与向量计算单元的处理宽度对齐，保证计算效率。
constexpr uint32_t kVecUnitLen = 32;
}  // namespace

__aicore__
void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling, GM_ADDR workspace)
{
    (void)workspace;  // 本算子无需 workspace

    // 1. 读取 tiling 数据
    TilingData tilingData;
    GetTiling(tiling, tilingData);

    const uint64_t totalLen = tilingData.totalLen;
    const uint32_t perCoreLen = tilingData.perCoreLen;
    const uint32_t coreIdx = AscendC::GetBlockIdx();

    // 2. 计算当前核负责的分片（起始偏移 + 长度）
    const uint64_t coreOffset = static_cast<uint64_t>(coreIdx) * perCoreLen;
    uint64_t curLen = perCoreLen;
    if (coreOffset + perCoreLen > totalLen) {
        curLen = totalLen - coreOffset;  // 最后一个核可能不足 perCoreLen
    }
    if (curLen == 0) {
        return;  // 当前核无数据可处理
    }

    // 3. 构造 GM（Global Memory）张量
    AscendC::Tensor xGm;
    AscendC::Tensor yGm;
    AscendC::Tensor zGm;
    xGm.SetGlobalBuffer(x);
    yGm.SetGlobalBuffer(y);
    zGm.SetGlobalBuffer(z);

    // 4. 申请 L1（Unified Buffer）空间，每块 kVecUnitLen 个 fp16 元素
    const uint32_t l1Bytes = kVecUnitLen * static_cast<uint32_t>(sizeof(half));
    AscendC::LocalTensor<half> xL1;
    xL1.SetLocalBuffer(AscendC::AllocTensor<half>(l1Bytes, AscendC::PIPE_MTE1));
    AscendC::LocalTensor<half> yL1;
    yL1.SetLocalBuffer(AscendC::AllocTensor<half>(l1Bytes, AscendC::PIPE_MTE1));
    AscendC::LocalTensor<half> zL1;
    zL1.SetLocalBuffer(AscendC::AllocTensor<half>(l1Bytes, AscendC::PIPE_V));

    // 5. 以向量粒度循环处理当前核分片
    uint64_t processed = 0;
    while (processed < curLen) {
        const uint64_t remain = curLen - processed;
        const uint32_t curVecLen =
            (remain >= kVecUnitLen) ? kVecUnitLen : static_cast<uint32_t>(remain);
        const uint32_t curVecBytes = curVecLen * static_cast<uint32_t>(sizeof(half));
        const uint32_t gmOffsetBytes =
            static_cast<uint32_t>((coreOffset + processed) * sizeof(half));

        // 5.1 数据搬运：GM -> L1
        AscendC::CopyIn(xL1, xGm, gmOffsetBytes, curVecBytes);
        AscendC::CopyIn(yL1, yGm, gmOffsetBytes, curVecBytes);

        // 5.2 向量计算：z = x + y（repeat 为元素个数）
        AscendC::Add(zL1, xL1, yL1, curVecLen);

        // 5.3 数据搬运：L1 -> GM
        AscendC::CopyOut(zGm, zL1, gmOffsetBytes, curVecBytes);

        processed += curVecLen;
    }

    // 6. 释放 L1 空间
    AscendC::FreeTensor(xL1, AscendC::PIPE_MTE1);
    AscendC::FreeTensor(yL1, AscendC::PIPE_MTE1);
    AscendC::FreeTensor(zL1, AscendC::PIPE_V);
}
