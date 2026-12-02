/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 参数定义与 Host 侧 Tiling 计算。
 *
 *        本头文件为 Host 侧与 Kernel 侧共用：
 *          - Host  侧 (op_host/add_custom.cpp) 用 CalcAddCustomTiling 计算切分参数；
 *          - Kernel 侧 (op_kernel/add_custom.cpp) 按值接收 AddCustomTilingData，
 *            并按字段完成多核切分、双缓冲流水线。
 *
 *        结构体为平凡 POD，可直接作为 <<<>>> 核函数实参传递。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/* float16 占 2 字节。Ascend C 的 DataCopy 要求 GM<->UB 搬运长度为 32 字节整数倍，
 * 因此单次 tile 的元素个数必须是 16 的倍数。 */
constexpr uint32_t ADD_CUSTOM_ALIGN_NUM = 16;

/* 双缓冲：每条 TQue 同时驻留 2 个 buffer。Host 与 Kernel 必须保持一致。 */
constexpr uint32_t ADD_CUSTOM_BUFFER_NUM = 2;

/* 期望每核的 tile 组数，用于把每核数据切得更细，提高流水并行度。 */
constexpr uint32_t ADD_CUSTOM_TARGET_TILE_PAIRS = 8;

/* 单个 tile 的最大元素数：1024 * 2B = 2KB，限制 UB 占用。 */
constexpr uint32_t ADD_CUSTOM_MAX_TILE_LENGTH = 1024;

/* 参与计算的最少元素数，用于决定启用多少个 AI Core。 */
constexpr uint32_t ADD_CUSTOM_MIN_ELEM_PER_CORE = 1024;

/**
 * @brief add_custom 算子 Tiling 数据结构（Host / Kernel 共用）
 */
struct AddCustomTilingData {
    uint32_t totalLength;   ///< 有效元素总数 = N2 * N1
    uint32_t blockDim;      ///< 启用的 AI Core 数（<<<>>> 的 numBlocks）
    uint32_t blockLength;   ///< 每个 Core 处理的元素数（已按 32B 对齐补零）
    uint32_t tileLength;    ///< 单次 CopyIn / Compute / CopyOut 的元素数
    uint32_t tileNum;       ///< 每核 tile 组数，实际循环次数 = tileNum * BUFFER_NUM
    uint32_t paddedLength;  ///< Host 侧 GM 缓冲元素数 = blockDim * blockLength
};

/** 向上对齐到 align 的整数倍 */
inline uint32_t AddCustomAlignUp(uint32_t value, uint32_t align)
{
    return ((value + align - 1) / align) * align;
}

/** 整数向上取整除法 */
inline uint32_t AddCustomCeilDiv(uint32_t a, uint32_t b)
{
    return (b == 0) ? 0 : (a + b - 1) / b;
}

/**
 * @brief 根据二维 Shape [N2, N1] 计算 Tiling 参数
 *
 *        ND 格式在 Global Memory 中按行优先连续排布，二维张量可无损展平为
 *        一维长度 totalLength = N2 * N1 进行逐元素加法。
 *
 *        为满足 DataCopy 的 32 字节对齐要求，per-core 长度按 16 个 half 向上
 *        对齐，GM 缓冲按 paddedLength = blockDim * blockLength 分配并在 Host
 *        侧尾部补零；只有前 totalLength 个元素是有效结果。
 *
 * @param n2       第 0 维大小
 * @param n1       第 1 维大小
 * @param coreNum  可用 AI Core 数（由命令行指定）
 * @return         Tiling 参数；非法 Shape 或溢出时 totalLength 为 0
 */
inline AddCustomTilingData CalcAddCustomTiling(uint32_t n2, uint32_t n1, uint32_t coreNum)
{
    AddCustomTilingData tiling = {};
    if (n2 == 0 || n1 == 0 || coreNum == 0) {
        return tiling;
    }

    const uint64_t total64 = static_cast<uint64_t>(n2) * static_cast<uint64_t>(n1);
    if (total64 > 0xFFFFFFFFULL) {
        return tiling;
    }
    tiling.totalLength = static_cast<uint32_t>(total64);

    /* 1) 选择参与计算的 AI Core 数：小 Shape 减少核数，避免每核数据过少。 */
    uint32_t wantCores = AddCustomCeilDiv(tiling.totalLength, ADD_CUSTOM_MIN_ELEM_PER_CORE);
    tiling.blockDim = (wantCores < coreNum) ? wantCores : coreNum;
    if (tiling.blockDim == 0) {
        tiling.blockDim = 1;
    }

    /* 2) 每核元素数按 32 字节对齐向上取整。 */
    uint32_t perCore = AddCustomAlignUp(
        AddCustomCeilDiv(tiling.totalLength, tiling.blockDim), ADD_CUSTOM_ALIGN_NUM);

    /* 3) 计算 tile 大小：尽量切成 TARGET_TILE_PAIRS 组，且为 16 的倍数、不超过上限。 */
    uint32_t desiredTileLength = AddCustomAlignUp(
        AddCustomCeilDiv(perCore, ADD_CUSTOM_TARGET_TILE_PAIRS * ADD_CUSTOM_BUFFER_NUM),
        ADD_CUSTOM_ALIGN_NUM);
    if (desiredTileLength < ADD_CUSTOM_ALIGN_NUM) {
        desiredTileLength = ADD_CUSTOM_ALIGN_NUM;
    }
    if (desiredTileLength > ADD_CUSTOM_MAX_TILE_LENGTH) {
        desiredTileLength = ADD_CUSTOM_MAX_TILE_LENGTH;
    }
    tiling.tileLength = desiredTileLength;

    /* 4) 每核以 tileLength * BUFFER_NUM 为一组，向上取整得到组数与每核总长度。 */
    uint32_t groupLength = tiling.tileLength * ADD_CUSTOM_BUFFER_NUM;
    tiling.tileNum = AddCustomCeilDiv(perCore, groupLength);
    if (tiling.tileNum == 0) {
        tiling.tileNum = 1;
    }
    tiling.blockLength = tiling.tileNum * groupLength;
    tiling.paddedLength = tiling.blockDim * tiling.blockLength;
    return tiling;
}

#endif  // ADD_CUSTOM_TILING_H
