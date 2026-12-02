/**
 * @file  add_custom.cpp
 * @brief AddCustom 算子 kernel 侧实现（Ascend C）
 *
 * 功能：对两个输入张量 x、y 执行逐元素加法，输出 z = x + y。
 * 约束：shape 为 2 维 [N2, N1]，数据类型 float16，数据格式 ND。
 */
#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

using namespace AscendC;

/* 每次搬运/计算的数据块按 32B 对齐（float16 为 16 个元素） */
constexpr uint32_t BLOCK_ALIGN = 16;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @param totalLength 总数据量（N2 * N1）
     * @param tileNum     每个核内再切分的分块数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        uint32_t coreNum = GetBlockNum();
        uint32_t coreIdx = GetBlockIdx();

        /* 均分多核：前 (totalLength % coreNum) 个核各多处理 1 个元素 */
        this->blockLength = totalLength / coreNum;
        if (coreIdx < totalLength % coreNum) {
            this->blockLength++;
            this->blockOffset = coreIdx * this->blockLength;
        } else {
            this->blockOffset = coreIdx * this->blockLength + totalLength % coreNum;
        }

        this->tileNum = tileNum;
        /* tileLength 向上按 32B 对齐，保证 DataCopy 对齐要求 */
        uint32_t tileLength = (this->blockLength + tileNum - 1) / tileNum;
        this->tileLength = (tileLength + BLOCK_ALIGN - 1) / BLOCK_ALIGN * BLOCK_ALIGN;

        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockOffset, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockOffset, this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->blockOffset, this->blockLength);

        /* 双缓冲：VECIN/VECOUT 各分配 BUFFER_NUM 块内存，隐藏搬运时延 */
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < tileNum; i++) {
            uint32_t curLen = CalcTileLength(i);
            if (curLen == 0) {
                break; /* 数据已处理完 */
            }
            CopyIn(i, curLen);
            Compute(i, curLen);
            CopyOut(i, curLen);
        }
    }

private:
    __aicore__ inline uint32_t CalcTileLength(uint32_t progress)
    {
        uint32_t remain = blockLength - progress * tileLength;
        return remain > tileLength ? tileLength : remain;
    }

    __aicore__ inline void CopyIn(uint32_t progress, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * tileLength], length);
        DataCopy(yLocal, yGm[progress * tileLength], length);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t progress, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        /* z = x + y（逐元素） */
        Add(zLocal, xLocal, yLocal, length);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t progress, uint32_t length)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * tileLength], zLocal, length);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    static constexpr uint32_t BUFFER_NUM = 2; /* 双缓冲深度 */

    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    uint32_t blockLength = 0; /* 当前核处理的总数据量 */
    uint32_t blockOffset = 0; /* 当前核数据在全局 tensor 中的起始偏移 */
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
};

/**
 * 核函数入口
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}
