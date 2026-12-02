/**
 * @file atanh_kernel.cpp
 * @brief atanh 算子 Kernel 侧实现
 *
 * 计算公式：atanh(x) = 0.5 * ln((1 + x) / (1 - x)) = 0.5 * (ln(1 + x) - ln(1 - x))
 * 数据类型：float16；数据格式：ND；逐元素计算，输出 shape 与输入一致。
 *
 * 并行策略：
 *   Host 侧 Tiling 将数据按 BLOCK_SIZE 个元素划分 block，均分到各 AICore
 *   （每核连续 blockNum 个 block）；Kernel 侧当前核负责自己的 block 序列，
 *   block 内以 VECTOR_SIZE 为粒度执行 CopyIn -> 向量计算 -> CopyOut。
 *
 * 注意：float16 向量计算要求每次处理的元素个数为 16 的整数倍，
 * 故输入元素总数应为 16 的整数倍（测试脚本按此生成数据）。
 */
#include <algorithm>

#include "kernel_operator.h"
#include "atanh_tiling.h"

using namespace AscendC;

namespace {

/**
 * @brief 单核计算主体
 * @param xAddr  输入 GM 地址
 * @param yAddr  输出 GM 地址
 * @param tilingGet Tiling 参数（由框架在入口填充）
 */
__aicore__ inline void AtanhKernel(GM_ADDR xAddr, GM_ADDR yAddr, const optiling::TilingGet &tilingGet)
{
    const optiling::TilingData &tiling = tilingGet.tilingData;
    uint32_t totalSize = tiling.totalSize;
    uint32_t blockSize = tiling.blockSize;
    uint32_t blockNum = tiling.blockNum;
    uint32_t coreNum = tiling.coreNum;
    uint32_t curCoreIndex = GetBlockNum();
    const uint32_t vectorSize = optiling::VECTOR_SIZE;

    if (totalSize == 0 || blockNum == 0 || coreNum == 0) {
        return;
    }

    // 本地张量（UB 内存分配）
    LocalTensor<half> xLocal;
    LocalTensor<half> yLocal;
    LocalTensor<half> tmpA;
    LocalTensor<half> tmpB;
    LocalTensor<half> oneLocal;
    LocalTensor<half> halfLocal;
    xLocal.AllocTensor(vectorSize);
    yLocal.AllocTensor(vectorSize);
    tmpA.AllocTensor(vectorSize);
    tmpB.AllocTensor(vectorSize);
    oneLocal.AllocTensor(vectorSize);
    halfLocal.AllocTensor(vectorSize);

    // 填充常量：1.0 与 0.5
    SetLocalTensor(oneLocal, static_cast<half>(1.0f), vectorSize);
    SetLocalTensor(halfLocal, static_cast<half>(0.5f), vectorSize);

    // 当前核连续负责 blockNum 个 block
    for (uint32_t i = 0; i < blockNum; i++) {
        uint32_t blockId = curCoreIndex * blockNum + i;
        uint32_t offset = blockId * blockSize;
        if (offset >= totalSize) {
            break;
        }
        uint32_t len = std::min(blockSize, totalSize - offset);

        GM_ADDR xBase = xAddr + static_cast<uint32_t>(offset) * static_cast<uint32_t>(sizeof(half));
        GM_ADDR yBase = yAddr + static_cast<uint32_t>(offset) * static_cast<uint32_t>(sizeof(half));

        // block 内以 VECTOR_SIZE 为粒度分块计算
        uint32_t done = 0;
        while (done < len) {
            uint32_t n = std::min(vectorSize, len - done);
            Tensor xIn(xBase + done * static_cast<uint32_t>(sizeof(half)));
            Tensor yOut(yBase + done * static_cast<uint32_t>(sizeof(half)));

            CopyIn(xIn, xLocal, n);

            // atanh(x) = 0.5 * (ln(1 + x) - ln(1 - x))
            Add(tmpA, xLocal, oneLocal, n);     // tmpA = 1 + x
            Sub(tmpB, oneLocal, xLocal, n);     // tmpB = 1 - x
            Log(tmpA, tmpA, n);                 // tmpA = ln(1 + x)
            Log(tmpB, tmpB, n);                 // tmpB = ln(1 - x)
            Sub(yLocal, tmpA, tmpB, n);         // yLocal = ln(1 + x) - ln(1 - x)
            Mul(yLocal, yLocal, halfLocal, n);  // y = 0.5 * yLocal

            CopyOut(yOut, yLocal, n);
            done += n;
        }
    }
}

}  // namespace

/**
 * @brief 算子 Kernel 入口
 * @param x  输入 GM 地址
 * @param y  输出 GM 地址
 * @param tilingGet Tiling 参数（框架自动填充）
 */
__global__ __aicore__ void my_atanh(GM_ADDR x, GM_ADDR y, optiling::TilingGet tilingGet)
{
    AtanhKernel(x, y, tilingGet);
}
