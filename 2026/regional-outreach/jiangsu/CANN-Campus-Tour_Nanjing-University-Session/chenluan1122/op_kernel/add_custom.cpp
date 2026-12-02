/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Kernel（AI Core）实现：z = x + y，逐元素加法。
 *
 * - 数据类型: float16 (half)
 * - 数据格式: ND
 * - Shape: 2D [N2, N1]，尺寸任意
 * - 编程模型: TPipe/TQue 队列流水线（MTE2 搬运与 Vector 计算重叠）
 *             + 多核并行（数据按 16 元素对齐切分，尾核兜底）
 *             + 尾部处理（不足 tileLength 的最后一块按对齐长度计算、按实际长度写回）
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 4;      // 队列深度（双缓冲以上，提升搬运/计算重叠度）
constexpr uint32_t HALF_ALIGN = 16;    // half 向量单元对齐粒度（32B / 2B = 16 个元素）

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t coreCount, uint32_t tileLength)
    {
        this->tileLength = tileLength;

        // 多核数据切分：
        // - 每个核的数据段起点 offset = coreCount * GetBlockIdx()，coreCount 为 16 的倍数，
        //   保证各核 GM 起始地址按 half 向量单元对齐；
        // - 最后一个参与计算的核处理剩余全部数据（含余数），数据不足时多余核直接跳过。
        uint32_t offset = coreCount * GetBlockIdx();
        this->thisLength = 0;
        if (offset < totalLength) {
            this->thisLength = coreCount;
            if (GetBlockIdx() == GetBlockNum() - 1) {
                this->thisLength = totalLength - offset;
            }
            if (this->thisLength > totalLength - offset) {
                this->thisLength = totalLength - offset;
            }
        }

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + offset, thisLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + offset, thisLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) + offset, thisLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        uint32_t tileCount = thisLength / tileLength;
        uint32_t tileTail = thisLength % tileLength;
        uint32_t totalTiles = tileCount + (tileTail > 0 ? 1 : 0);
        if (totalTiles == 0) {
            return;
        }

        constexpr uint32_t PROLOGUE = BUFFER_NUM - 1;

        // 序言段：预取前 BUFFER_NUM - 1 块数据入 VECIN 队列
        for (uint32_t i = 0; i < totalTiles && i < PROLOGUE; i++) {
            CopyIn(i, totalTiles);
        }

        // 稳态段：预取下一块 + 计算当前块 + 写回较早的块，三段并行推进
        for (uint32_t i = 0; i < totalTiles; i++) {
            if (i + PROLOGUE < totalTiles) {
                CopyIn(i + PROLOGUE, totalTiles);
            }
            Compute(i, totalTiles);
            if (i >= PROLOGUE) {
                CopyOut(i - PROLOGUE, totalTiles);
            }
        }

        // 收尾段：排空 VECOUT 队列中剩余结果
        uint32_t drained = (totalTiles > PROLOGUE) ? (totalTiles - PROLOGUE) : 0;
        for (uint32_t i = drained; i < totalTiles; i++) {
            CopyOut(i, totalTiles);
        }
    }

private:
    // 第 idx 块的元素数（最后一块可能是 < tileLength 的尾部块）
    __aicore__ inline uint32_t BlockLength(uint32_t idx, uint32_t totalTiles)
    {
        uint32_t tileCount = thisLength / tileLength;
        if (idx < tileCount) {
            return tileLength;
        }
        return thisLength - tileCount * tileLength;
    }

    // MTE2: GM -> UB，搬运第 idx 块输入数据并入队
    __aicore__ inline void CopyIn(uint32_t idx, uint32_t totalTiles)
    {
        uint32_t offset = idx * tileLength;
        uint32_t length = BlockLength(idx, totalTiles);

        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[offset], length);
        DataCopy(yLocal, yGm[offset], length);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // Vector: zLocal = xLocal + yLocal
    // 尾部块按 16 元素对齐长度计算（UB 空间充足，越界部分为无效数据），
    // 写回时只写实际长度，因此不会产生 GM 越界读写。
    __aicore__ inline void Compute(uint32_t idx, uint32_t totalTiles)
    {
        uint32_t length = BlockLength(idx, totalTiles);
        uint32_t calLength = (length + HALF_ALIGN - 1) / HALF_ALIGN * HALF_ALIGN;

        LocalTensor<half> xLocal = inQueueX.DeQue();
        LocalTensor<half> yLocal = inQueueY.DeQue();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, calLength);
        outQueueZ.EnQue(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // MTE3: UB -> GM，写回第 idx 块结果
    __aicore__ inline void CopyOut(uint32_t idx, uint32_t totalTiles)
    {
        uint32_t offset = idx * tileLength;
        uint32_t length = BlockLength(idx, totalTiles);

        LocalTensor<half> zLocal = outQueueZ.DeQue();
        DataCopy(zGm[offset], zLocal, length);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    uint32_t thisLength;  // 本核负责的元素个数
    uint32_t tileLength;  // 分块元素数
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT();
    InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.coreCount, tilingData.tileLength);
    op.Process();

    PipeBarrier<PIPE_ALL>();
}
