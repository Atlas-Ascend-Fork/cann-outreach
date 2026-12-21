/*
 * Copyright (c) 2026 CANN Outreach Contributors
 *
 * add_custom 算子 Kernel 侧（Device）实现
 *
 * 功能     : 逐元素加法 z = x + y
 * 输入     : x, y —— 2 维张量 [N2, N1], float16, ND
 * 输出     : z    —— 2 维张量 [N2, N1], float16, ND
 * 实现策略 : Ascend C 矢量编程三级流水线（CopyIn -> Compute -> CopyOut）+ 双缓冲（BUFFER_NUM=2）
 *            - 全程使用 64 位指针偏移，避免超大张量下的 32 位截断；
 *            - 各 AI Core 起始地址均按 32B（16 个 float16）对齐；
 *            - 32B 对齐块采用高效 DataCopy；非对齐尾块统一采用 DataCopyPad 精确按字节搬运，
 *              严格不越过 coreLength 边界。
 */
#include "kernel_operator.h"

#ifndef DTYPE_X
#define DTYPE_X half
#endif
#ifndef DTYPE_Y
#define DTYPE_Y half
#endif
#ifndef DTYPE_Z
#define DTYPE_Z half
#endif

using namespace AscendC;

namespace {

constexpr int32_t BUFFER_NUM   = 2;  // 双缓冲，隐藏 GM<->UB 搬运延迟
constexpr uint32_t ALIGN_ELEMS = 16; // 16 * sizeof(half) = 32 Bytes

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint64_t totalLength,
                                uint64_t formerLength,
                                uint64_t tailLength,
                                uint32_t formerNum,
                                uint32_t tileLength)
    {
        this->tileLength = tileLength;
        this->coreLength = 0;

        if (totalLength == 0 || tileLength == 0) {
            return;
        }

        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t blockNum = GetBlockNum();
        uint64_t coreOffset = 0;

        if (blockIdx < formerNum) {
            coreOffset = static_cast<uint64_t>(blockIdx) * formerLength;
            this->coreLength = formerLength;
        } else {
            coreOffset = static_cast<uint64_t>(formerNum) * formerLength +
                         static_cast<uint64_t>(blockIdx - formerNum) * tailLength;
            this->coreLength = tailLength;
        }

        // 最后一个有效核按真实剩余元素数截断，兼容任意 [N2, N1]（含非 32B 对齐尺寸）
        if (coreOffset >= totalLength) {
            this->coreLength = 0;
            return;
        }
        uint64_t remaining = totalLength - coreOffset;
        if ((blockNum > 0 && blockIdx == blockNum - 1) || this->coreLength > remaining) {
            this->coreLength = remaining;
        }

        // 保留 64 位基地址指针，避免大张量下 GlobalTensor 32 位索引/长度溢出
        this->xBase = reinterpret_cast<__gm__ DTYPE_X *>(x) + coreOffset;
        this->yBase = reinterpret_cast<__gm__ DTYPE_Y *>(y) + coreOffset;
        this->zBase = reinterpret_cast<__gm__ DTYPE_Z *>(z) + coreOffset;

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Y));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Z));
    }

    __aicore__ inline void Process()
    {
        if (this->coreLength == 0) {
            return;
        }

        for (uint64_t offset = 0; offset < this->coreLength; offset += this->tileLength) {
            uint64_t remain = this->coreLength - offset;
            uint32_t curLen = (remain > this->tileLength)
                                  ? this->tileLength
                                  : static_cast<uint32_t>(remain);
            CopyIn(offset, curLen);
            Compute(curLen);
            CopyOut(offset, curLen);
        }
    }

private:
    __aicore__ inline void CopyIn(uint64_t offset, uint32_t curLen)
    {
        GlobalTensor<DTYPE_X> xTileGm;
        GlobalTensor<DTYPE_Y> yTileGm;
        xTileGm.SetGlobalBuffer(this->xBase + offset, curLen);
        yTileGm.SetGlobalBuffer(this->yBase + offset, curLen);

        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.AllocTensor<DTYPE_Y>();

        if ((curLen % ALIGN_ELEMS) == 0) {
            DataCopy(xLocal, xTileGm, curLen);
            DataCopy(yLocal, yTileGm, curLen);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(DTYPE_X)), 0, 0, 0};
            DataCopyPadExtParams<DTYPE_X> padParamsX{false, 0, 0, 0};
            DataCopyPadExtParams<DTYPE_Y> padParamsY{false, 0, 0, 0};
            DataCopyPad(xLocal, xTileGm, copyParams, padParamsX);
            DataCopyPad(yLocal, yTileGm, copyParams, padParamsY);
        }

        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t curLen)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.DeQue<DTYPE_Y>();
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.AllocTensor<DTYPE_Z>();

        // 矢量逐元素加法: z = x + y
        Add(zLocal, xLocal, yLocal, curLen);

        outQueueZ.EnQue<DTYPE_Z>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint64_t offset, uint32_t curLen)
    {
        GlobalTensor<DTYPE_Z> zTileGm;
        zTileGm.SetGlobalBuffer(this->zBase + offset, curLen);

        LocalTensor<DTYPE_Z> zLocal = outQueueZ.DeQue<DTYPE_Z>();

        if ((curLen % ALIGN_ELEMS) == 0) {
            DataCopy(zTileGm, zLocal, curLen);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(DTYPE_Z)), 0, 0, 0};
            DataCopyPad(zTileGm, zLocal, copyParams);
        }

        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    __gm__ DTYPE_X *xBase{nullptr};
    __gm__ DTYPE_Y *yBase{nullptr};
    __gm__ DTYPE_Z *zBase{nullptr};
    uint64_t coreLength{0};
    uint32_t tileLength{0};
};

} // namespace

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAddCustom op;
    op.Init(x, y, z,
            tilingData.totalLength,
            tilingData.formerLength,
            tilingData.tailLength,
            tilingData.formerNum,
            tilingData.tileLength);
    op.Process();
}
