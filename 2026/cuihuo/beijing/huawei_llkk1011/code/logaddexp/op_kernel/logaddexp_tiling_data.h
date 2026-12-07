#ifndef _LOGADDEXP_TILING_DATA_H_
#define _LOGADDEXP_TILING_DATA_H_

struct LogaddexpTilingData {
    // 所有输入元素的总数 N（将 1~2 维 shape 展平后的元素个数）
    int64_t totalLength = 0;

    // 实际参与计算的 AI Core 个数（blockDim），满足 1 <= blockDim <= totalLength
    int64_t blockDim = 1;

    // 多核均匀切分：每个核处理的基础元素数 = totalLength / blockDim
    int64_t coreDataLength = 0;

    // 余数：前 tailCoreNum 个核各多处理 1 个元素，保证负载均衡。
    // 第 i 个核（从 0 开始）处理的元素数 = coreDataLength + (i < tailCoreNum ? 1 : 0)
    // 第 i 个核的起始偏移       = i * coreDataLength + min(i, tailCoreNum)
    int64_t tailCoreNum = 0;

    // 单核内 UB 分块长度（元素数），已按 float32 的 32B（8 元素）对齐。
    // 单核循环次数 = ceil(该核元素数 / ubTileLength)，最后一块可能不足 ubTileLength。
    int64_t ubTileLength = 0;
};
#endif
