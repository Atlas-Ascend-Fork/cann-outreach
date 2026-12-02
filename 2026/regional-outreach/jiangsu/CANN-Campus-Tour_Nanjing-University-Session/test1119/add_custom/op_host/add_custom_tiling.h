/**
 * add_custom 算子：Host / Kernel 共享的 Tiling 结构与编译期常量
 *
 * 说明：
 *   原工程 add_custom.cpp 为单编译单元实现（Kernel 侧 + Host 侧同 TU），
 *   为了让目录结构符合算子工程规范，这里只把"Host 与 Kernel 共享"的
 *   数据结构与常量抽到 op_host/add_custom_tiling.h，
 *   Kernel 侧实现仍保留在 op_kernel/add_custom.cpp 中（同一 TU 内完成
 *   kernel 与 host 入口，CPU 调试版与 NPU 版分别以不同宏编译）。
 *
 * Shape: [N2, N1]（2 维），数据类型：float16，数据格式：ND。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// Host 与 Kernel 共享的分块信息
struct AddCustomTilingData {
    uint32_t totalLength;  // 张量总元素个数 = N2 * N1（host 侧保证为 16 的倍数）
    uint32_t blockDim;     // 实际使用的核数
    uint32_t tileNum;      // 每个核心的满块次数（不含部分块）
    uint32_t tileLength;   // 每个满块的元素个数（16 的倍数）
    uint32_t remain;       // 每个核尾部部分块的元素个数（16 的倍数，可为 0）
};

constexpr uint32_t BUFFER_NUM = 2;        // 双缓冲，提升流水线效率
constexpr uint32_t TILE_MAX_ELEM = 8192;  // 每块最多 8192 个 half（16KB）
constexpr uint32_t ALIGN_NUM = 16;        // half 下 32 字节 = 16 个元素

/**
 * Host 侧 Tiling 计算（CPU 调试版 / NPU 运行版 / main.cpp 共用同一份实现）：
 *   - blockLength 按核数均分，尾部余数并入部分块；
 *   - tileLength 与 remain 均按 ALIGN_NUM（16 元素 = 32B）对齐，
 *     host 侧需保证输入张量内存按此补齐（ND 常规形状天然满足）。
 */
inline void AddCustomComputeTiling(uint32_t totalLength, uint32_t coreNum,
                                   AddCustomTilingData &tiling)
{
    tiling.totalLength = totalLength;

    // 核数除不超过总长度外，还必须保证每核至少拿到一个对齐块（blockLength >= ALIGN_NUM）。
    // 否则 blockLength / ALIGN_NUM 会向下取整为 0，tileLength 变成 0，该核一个元素都不会搬运。
    uint32_t maxBlockDim = totalLength / ALIGN_NUM;
    if (maxBlockDim == 0) {
        maxBlockDim = 1; // totalLength < ALIGN_NUM：只能单核，且要求调用方按 16 元素补齐
    }
    uint32_t wantBlockDim = coreNum > totalLength ? totalLength : coreNum;
    tiling.blockDim = wantBlockDim > maxBlockDim ? maxBlockDim : wantBlockDim;
    if (tiling.blockDim == 0) {
        tiling.blockDim = 1;
    }

    uint32_t blockLength = totalLength / tiling.blockDim;
    uint32_t tileNum = (blockLength + TILE_MAX_ELEM - 1) / TILE_MAX_ELEM;
    if (tileNum == 0) {
        tileNum = 1;
    }
    uint32_t tileLength = blockLength / tileNum / ALIGN_NUM * ALIGN_NUM; // 向下对齐
    uint32_t remain = blockLength - tileNum * tileLength;                // 尾部余数（对齐由 host 补齐保证）

    tiling.tileNum = tileNum;
    tiling.tileLength = tileLength;
    tiling.remain = remain / ALIGN_NUM * ALIGN_NUM;
}

#endif // ADD_CUSTOM_TILING_H
