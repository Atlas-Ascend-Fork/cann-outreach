/**
 * @file add_custom_kernel.cpp
 * @brief add_custom 算子 Ascend C kernel 实现：逐元素加法，z = x + y
 *
 * 算子规格：
 *   - 输入  x：2D [N2, N1]，float16，ND
 *   - 输入  y：2D [N2, N1]，float16，ND
 *   - 输出  z：2D [N2, N1]，float16，ND
 *
 * 实现策略：
 *   - ND 格式内存连续，将 2D 张量按 1D 元素序列处理；
 *   - 按 AI Core 数量静态切分（余数归末尾 core）；
 *   - 每个 core 分块循环：DataCopy GM->UB -> Add 向量算子 -> DataCopy UB->GM。
 */
#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

namespace {
// 每个搬运块 16K 个 Half 元素（32KB），A/B/L 三个队列合计约 96KB UB，
// 在 910 系列 AI Core 的 UB 预算内留有充分余量。
constexpr int32_t COPY_BLOCK_SIZE = 16 * 1024;
}  // namespace

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    // 1. 读取 host 侧 Tiling 计算出的参数
    const TilingParams tiling{};
    const int32_t totalSize = tiling.totalSize;
    const int32_t blockNum  = tiling.blockNum;

    // 2. 计算本 core 负责的数据切片（静态均分，余数归末尾 core）
    const int32_t coreId   = GetCoreId();
    const int32_t coreStep = totalSize / blockNum + (totalSize % blockNum != 0 ? 1 : 0);
    int32_t offset = coreId * coreStep;
    if (offset >= totalSize) {
        return;  // 本 core 无数据
    }
    int32_t remainSize = (coreStep < totalSize - offset) ? coreStep : (totalSize - offset);

    // 3. 创建流水线与队列：x 入 A 队列、y 入 B 队列、结果走 L 队列写回
    TPipe pipe;
    TQue<QuePosition::AQ, 1, 1, DataTransferType::COPY_IN> aQueue(pipe);
    TQue<QuePosition::BQ, 1, 1, DataTransferType::COPY_IN> bQueue(pipe);
    TQue<QuePosition::LQ, 1, 1, DataTransferType::COPY_OUT> cQueue(pipe);

    auto aLocal = aQueue.AllocTQue<Half>();
    auto bLocal = bQueue.AllocTQue<Half>();
    auto cLocal = cQueue.AllocTQue<Half>();

    // 4. 取 GM 地址
    __gm__ Half *gmX = x;
    __gm__ Half *gmY = y;
    __gm__ Half *gmZ = z;

    // 5. 分块循环：GM->UB 搬运 -> 向量加法 -> UB->GM 写回
    while (remainSize > 0) {
        const int32_t blockSize = (COPY_BLOCK_SIZE < remainSize) ? COPY_BLOCK_SIZE : remainSize;

        DataCopy(aLocal, gmX + offset, blockSize);
        DataCopy(bLocal, gmY + offset, blockSize);
        Add(cLocal, aLocal, bLocal, blockSize);
        DataCopy(gmZ + offset, cLocal, blockSize);

        offset += blockSize;
        remainSize -= blockSize;
    }
}
