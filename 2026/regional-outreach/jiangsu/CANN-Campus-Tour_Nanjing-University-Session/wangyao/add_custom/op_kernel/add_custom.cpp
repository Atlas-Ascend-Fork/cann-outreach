/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Kernel 侧实现：z = x + y（逐元素加法）
 *
 * 输入 / 输出：x、y、z 均为 2 维张量 [N2, N1]，float16，ND 格式。
 * Kernel 侧将 [N2, N1] 视为 N1 * N2 个连续元素的一维数据（ND 连续存放）。
 *
 * 流水结构：CopyIn(GM->UB) -> Compute(Add) -> CopyOut(UB->GM)，双缓冲掩盖搬运时延。
 * 对齐处理：数据按 32B（16 个 fp16 元素）对齐切块，主体使用 DataCopy 搬移；
 *           末尾不足 32B 的部分使用 DataCopyPad 搬移，保证任意 N1 * N2 均可正确计算。
 */

#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t BUFFER_NUM = 2;          // 双缓冲
constexpr uint32_t ALIGN_NUM_F16 = 16;     // float16 下 32B 对应 16 个元素
}  // namespace

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength,
                                uint32_t perCoreLength, uint32_t tileLength, uint32_t tileNum,
                                uint32_t alignNum)
    {
        this->totalLength = totalLength;
        this->perCoreLength = perCoreLength;
        this->tileLength = (tileLength == 0) ? ALIGN_NUM_F16 : tileLength;
        this->tileNum = tileNum;
        this->alignNum = (alignNum == 0) ? ALIGN_NUM_F16 : alignNum;

        // perCoreLength 已按 32B 对齐，因此每个核的起始偏移天然满足 DataCopy 对齐要求
        this->startOffset = GetBlockIdx() * this->perCoreLength;
        if (this->startOffset < this->totalLength) {
            uint32_t leftLength = this->totalLength - this->startOffset;
            this->coreLength = (leftLength < this->perCoreLength) ? leftLength : this->perCoreLength;
        } else {
            this->coreLength = 0;
        }
        if (this->coreLength == 0) {
            return;  // 该核无数据（数据量小于核数时会出现），直接退出
        }

        xGm.SetGlobalBuffer((__gm__ half *)x + this->startOffset, this->coreLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->startOffset, this->coreLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->startOffset, this->coreLength);

        // 每个队列 BUFFER_NUM 块，每块 tileLength 个 fp16 元素（字节数由 tiling 保证 32B 对齐）
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (this->coreLength == 0) {
            return;
        }

        // 主体长度：alignNum 的整数倍；剩余部分（< alignNum）作为尾块
        uint32_t mainLength = this->coreLength - (this->coreLength % this->alignNum);
        uint32_t offset = 0;

        // 1) 整 tile 循环
        while (offset + this->tileLength <= mainLength) {
            CopyIn(offset, this->tileLength);
            Compute(this->tileLength);
            CopyOut(offset, this->tileLength);
            offset += this->tileLength;
        }

        // 2) 主体剩余：长度仍是 alignNum 的整数倍，但不足一个 tile
        if (offset < mainLength) {
            uint32_t restLength = mainLength - offset;
            CopyIn(offset, restLength);
            Compute(restLength);
            CopyOut(offset, restLength);
            offset += restLength;
        }

        // 3) 尾块：不足 32B 的部分，使用 DataCopyPad 搬移
        if (offset < this->coreLength) {
            ProcessTail(offset, this->coreLength - offset);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t dataNum)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[offset], dataNum);   // dataNum 为元素个数，且已 32B 对齐
        DataCopy(yLocal, yGm[offset], dataNum);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t dataNum)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, dataNum);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t dataNum)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[offset], zLocal, dataNum);
        outQueueZ.FreeTensor(zLocal);
    }

    /**
     * 尾块处理：长度 1 ~ alignNum-1 个元素，不足 32B，不能用 DataCopy，
     * 改用 DataCopyPad 按字节长度搬入 / 搬出。
     */
    __aicore__ inline void ProcessTail(uint32_t offset, uint32_t dataNum)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = dataNum * sizeof(half);   // 非对齐块长，单位为字节
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        DataCopyPadExtParams<half> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;

        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopyPad(xLocal, xGm[offset], copyParams, padParams);
        DataCopyPad(yLocal, yGm[offset], copyParams, padParams);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);

        Compute(dataNum);

        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopyPad(zGm[offset], zLocal, copyParams);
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
    uint32_t totalLength = 0;
    uint32_t perCoreLength = 0;
    uint32_t coreLength = 0;
    uint32_t startOffset = 0;
    uint32_t tileLength = 0;
    uint32_t tileNum = 0;
    uint32_t alignNum = ALIGN_NUM_F16;
};

/**
 * 核函数入口：函数名须与算子名（kernel name）一致，为 add_custom。
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    (void)workspace;  // 本算子不使用 workspace

    GET_TILING_DATA(tilingData, tiling);

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.perCoreLength, tilingData.tileLength,
            tilingData.tileNum, tilingData.alignNum);

    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}
