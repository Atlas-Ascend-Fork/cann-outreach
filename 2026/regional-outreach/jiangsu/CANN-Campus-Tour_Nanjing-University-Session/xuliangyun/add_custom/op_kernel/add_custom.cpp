/**
 * \file add_custom.cpp
 * \brief AddCustom 算子 Kernel 侧实现：z = x + y（逐元素加法，2D broadcast，fp16，ND）
 *
 * Shape 语义：
 *   x: [Hx, Wx]  y: [Hy, Wy]  z: [H, W]
 *   H = max(Hx, Hy)，W = max(Wx, Wy)
 *   每一维：二者相等，或其中一方为 1（broadcast）
 *   W 必须是 16 的倍数（32 字节对齐搬运）
 *
 * 实现方案（C 语言风格 + Ping/Pong 双 buffer 流水）：
 *   1. 二维切分：行 × 列块（每列块 BLOCK_DIM=1024 个元素），
 *      tile 总数 = H * ceil(W/BLOCK_DIM)，第 b 号 block 处理 t = b, b+blockNum, ...
 *   2. 输入连续维为 1 的标量广播：搬运包含目标元素的 32B 对齐块，
 *      标量读出目标元素后用 asc_duplicate 扩展为整块
 *   3. 流水同步：asc_lock/asc_unlock 管理 MTE2(搬入) -> V(计算) -> MTE3(搬出)
 *
 * UB 占用：2 组(Ping/Pong) × 5 块(xTile/yTile/zTile/xFull/yFull) × 2KB = 20KB
 *
 * 说明：CANN 框架对算子 tensor 的 GM 地址按 512 字节对齐并补齐，
 *       因此标量广播场景读取 32B 块不会越出分配区域。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

// 互斥锁编号：0/1 为 Ping/Pong 输入组（保护 xTile/yTile），2/3 为 Ping/Pong 输出组（保护 zTile）
constexpr uint8_t MUTEX_IN_PING = 0;
constexpr uint8_t MUTEX_IN_PONG = 1;
constexpr uint8_t MUTEX_OUT_PING = 2;
constexpr uint8_t MUTEX_OUT_PONG = 3;

extern "C" __global__ __aicore__ void add_custom(
    __gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    InitSocState();
    (void)workspace; // 本算子不使用 workspace

    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    // ---- UB 布局：Ping/Pong 两组，每组 5 块，每块 BLOCK_DIM 个 fp16（2KB）----
    __ubuf__ half xTileP[AddCustomTilingData::BLOCK_DIM];
    __ubuf__ half yTileP[AddCustomTilingData::BLOCK_DIM];
    __ubuf__ half zTileP[AddCustomTilingData::BLOCK_DIM];
    __ubuf__ half xFullP[AddCustomTilingData::BLOCK_DIM];
    __ubuf__ half yFullP[AddCustomTilingData::BLOCK_DIM];
    __ubuf__ half xTileQ[AddCustomTilingData::BLOCK_DIM];
    __ubuf__ half yTileQ[AddCustomTilingData::BLOCK_DIM];
    __ubuf__ half zTileQ[AddCustomTilingData::BLOCK_DIM];
    __ubuf__ half xFullQ[AddCustomTilingData::BLOCK_DIM];
    __ubuf__ half yFullQ[AddCustomTilingData::BLOCK_DIM];

    const uint32_t blockIdx = GetBlockIdx();
    const uint32_t blockNum = GetBlockNum();

    const uint32_t W = tilingData.zShape1;
    const uint32_t Hx = tilingData.xShape0;
    const uint32_t Wx = tilingData.xShape1;
    const uint32_t Hy = tilingData.yShape0;
    const uint32_t Wy = tilingData.yShape1;
    const uint32_t colBlocks = tilingData.colBlocks;
    const uint32_t lastColCount = tilingData.lastColCount;
    const uint32_t tileNum = tilingData.tileNum;

    // 连续维为 1：该输入按行标量广播（走 dup 扩展路径）
    const bool xScalar = (Wx == 1);
    const bool yScalar = (Wy == 1);

    __gm__ half *xGm = (__gm__ half *)x;
    __gm__ half *yGm = (__gm__ half *)y;
    __gm__ half *zGm = (__gm__ half *)z;

    for (uint32_t t = blockIdx; t < tileNum; t += blockNum) {
        const uint32_t row = t / colBlocks;
        const uint32_t colIdx = t % colBlocks;
        const uint32_t colStart = colIdx * AddCustomTilingData::BLOCK_DIM;
        const uint32_t tileLen = (colIdx == colBlocks - 1) ? lastColCount : AddCustomTilingData::BLOCK_DIM;

        const uint32_t g = t & 1u; // Ping/Pong 组
        const uint8_t inMutex = (g == 0) ? MUTEX_IN_PING : MUTEX_IN_PONG;
        const uint8_t outMutex = (g == 0) ? MUTEX_OUT_PING : MUTEX_OUT_PONG;

        __ubuf__ half *xB = (g == 0) ? xTileP : xTileQ;
        __ubuf__ half *yB = (g == 0) ? yTileP : yTileQ;
        __ubuf__ half *zB = (g == 0) ? zTileP : zTileQ;
        __ubuf__ half *xFull = (g == 0) ? xFullP : xFullQ;
        __ubuf__ half *yFull = (g == 0) ? yFullP : yFullQ;

        // broadcast 后的行号：该输入第 0 维为 1 时固定取第 0 行
        const uint32_t xRow = (Hx == 1) ? 0 : row;
        const uint32_t yRow = (Hy == 1) ? 0 : row;

        // ---- MTE2：GM -> UB ----
        asc_lock(PIPE_MTE2, inMutex);
        if (!xScalar) {
            const uint32_t xOff = xRow * Wx + colStart;
            asc_copy_gm2ub_align(xB, xGm + xOff, tileLen * sizeof(half));
        } else {
            // 标量广播：搬运包含 x[xRow] 的 32B 对齐块
            const uint32_t chunkBase =
                (xRow / AddCustomTilingData::CHUNK_ELEMS) * AddCustomTilingData::CHUNK_ELEMS;
            asc_copy_gm2ub_align(xB, xGm + chunkBase, AddCustomTilingData::CHUNK_ELEMS * sizeof(half));
        }
        if (!yScalar) {
            const uint32_t yOff = yRow * Wy + colStart;
            asc_copy_gm2ub_align(yB, yGm + yOff, tileLen * sizeof(half));
        } else {
            const uint32_t chunkBase =
                (yRow / AddCustomTilingData::CHUNK_ELEMS) * AddCustomTilingData::CHUNK_ELEMS;
            asc_copy_gm2ub_align(yB, yGm + chunkBase, AddCustomTilingData::CHUNK_ELEMS * sizeof(half));
        }
        asc_unlock(PIPE_MTE2, inMutex);

        // ---- V：UB 计算 ----
        asc_lock(PIPE_V, inMutex);   // 等待本组输入搬入完成
        asc_lock(PIPE_V, outMutex);  // 等待本组输出 buffer 上一轮搬出完成
        const __ubuf__ half *xSrc = xB;
        const __ubuf__ half *ySrc = yB;
        if (xScalar) {
            // 标量读出目标元素（S pipe），再扩展为整块
            const half xv = xB[xRow % AddCustomTilingData::CHUNK_ELEMS];
            asc_duplicate(xFull, xv, tileLen);
            xSrc = xFull;
        }
        if (yScalar) {
            const half yv = yB[yRow % AddCustomTilingData::CHUNK_ELEMS];
            asc_duplicate(yFull, yv, tileLen);
            ySrc = yFull;
        }
        asc_add(zB, xSrc, ySrc, tileLen);
        asc_unlock(PIPE_V, inMutex);
        asc_unlock(PIPE_V, outMutex);

        // ---- MTE3：UB -> GM ----
        asc_lock(PIPE_MTE3, outMutex); // 等待本组结果计算完成
        const uint32_t zOff = row * W + colStart;
        asc_copy_ub2gm_align(zGm + zOff, zB, tileLen * sizeof(half));
        asc_unlock(PIPE_MTE3, outMutex);
    }

    PipeBarrier<PIPE_ALL>();
}
