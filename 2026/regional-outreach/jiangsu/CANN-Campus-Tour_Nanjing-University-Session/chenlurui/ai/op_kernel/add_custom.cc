/**
 * @file add_custom.cc
 * AddCustom 算子 Kernel 侧实现（Ascend C）。
 *
 * 功能：逐元素加法  z = x + y
 *   输入 x / y：2D [N2, N1]，float16（half），ND 格式
 *   输出 z   ：2D [N2, N1]，float16（half），ND 格式
 *
 * 实现：
 *   - 将输入按固定块（BLOCK_SIZE 个 half）切分，多核按 block 轮转分配；
 *   - 每块经 UB（统一缓冲）TQue 搬运，向量单元执行 Add，结果写回 GM；
 *   - 尾块按 totalElements 处理不足 BLOCK_SIZE 的元素数。
 *
 * 依赖：
 *   - kernel_operator.h   : Ascend C 运行时
 *   - add_custom_tiling.h : 由 op_host/add_custom.tiling 生成（Tiling 布局）
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

namespace {
// 每个 block 处理的最大元素数（half）。
// 与 op_host/default/op_proto.cpp 中的 kBlockSize 保持一致。
// 三块 UB 缓冲（x、y、z）各占 BLOCK_SIZE * sizeof(half) = 32KB，
// 合计 96KB，小于 Ascend 910B 的 256KB UB 空间。
constexpr uint32_t BLOCK_SIZE = 16 * 1024;
}  // namespace

__aicore__ void AddCustom(__gm__ half *x, __gm__ half *y, __gm__ half *z,
                          __gm__ AddCustomTiling *tiling)
{
    const uint32_t blockSize = tiling->blockSize;
    const uint32_t blockCount = tiling->blockCount;
    const uint32_t totalElements = tiling->totalElements;

    TPipe pipe;

    // UB 缓冲：x / y / 结果 z 各一块，均位于向量计算区（VECCALC）
    TQue<QuePos::VECCALC, 1, uint32_t, DataType::HALF> xQ(
        pipe, QuePosition::VECCALC, 0, BLOCK_SIZE * sizeof(half));
    TQue<QuePos::VECCALC, 1, uint32_t, DataType::HALF> yQ(
        pipe, QuePosition::VECCALC, 1, BLOCK_SIZE * sizeof(half));
    TQue<QuePos::VECCALC, 1, uint32_t, DataType::HALF> zQ(
        pipe, QuePosition::VECCALC, 2, BLOCK_SIZE * sizeof(half));

    DTensor<half> xBlock = xQ.AllocTensor<half>();
    DTensor<half> yBlock = yQ.AllocTensor<half>();
    DTensor<half> zBlock = zQ.AllocTensor<half>();

    // 多核划分：block 在核间轮转分配，余数分给靠前的核
    const uint32_t coreId = GetCoreId();
    const uint32_t coreNum = GetCoreNum();
    const uint32_t base = blockCount / coreNum;
    const uint32_t extra = blockCount % coreNum;
    const uint32_t startBlock = coreId * base + (coreId < extra ? coreId : extra);
    const uint32_t myCount = base + (coreId < extra ? 1 : 0);

    for (uint32_t i = 0; i < myCount; ++i) {
        const uint32_t blockIdx = startBlock + i;
        const uint64_t offset = static_cast<uint64_t>(blockIdx) * blockSize;
        // 处理尾块：最后一块元素数可能不足 blockSize
        const uint64_t remain = (offset < totalElements) ? (totalElements - offset) : 0;
        const uint32_t curSize = (remain < blockSize) ? static_cast<uint32_t>(remain) : blockSize;
        if (curSize == 0) {
            break;
        }

        // 1) GM -> UB：搬运 x / y 当前块
        DataCopy(xQ.Get(), x + offset, curSize);
        DataCopy(yQ.Get(), y + offset, curSize);
        xQ.EnQue();
        yQ.EnQue();

        // 2) UB 内向量加法：z = x + y
        zQ.WaitFrontEmpty();
        Add(zBlock, xBlock, yBlock, curSize);
        zQ.EnQue();

        // 3) UB -> GM：写回结果
        DataCopy(z + offset, zBlock, curSize);

        // 4) 释放 UB 缓冲，供下一轮复用
        zQ.Empty();
        xQ.Empty();
        yQ.Empty();
    }
}
