/*
 * Relu 算子 (Ascend C)
 *
 * 功能     ：按元素做线性整流 z = max(x, 0)，负值置0，非负值原样输出
 * 输入     ：x，4维张量 [N4, N3, N2, N1]，float16(half)，ND
 * 输出     ：z，shape与输入相同，float16(half)，ND
 * 框架     ：Ascend C 矢量编程范式（CopyIn -> Compute -> CopyOut 三级流水）
 *
 * 说明     ：4维shape对逐元素算子而言等价于一维长度 totalLength = N4*N3*N2*N1，
 *            总长度由 Host 侧通过 TilingData 传入，支持任意 4 维 shape。
 *            采用多核并行 + 核内 tile 切分 + double buffer。
 */
#include "kernel_operator.h"
#include "relu_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // double buffer

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        this->totalLength = totalLength;
        this->tileNum = tileNum;

        // 多核并行：按核数平分数据，计算当前核处理的数据段
        uint32_t coreNum = GetBlockNum();
        blockLength = totalLength / coreNum;
        // 数据总数不能被核数整除时，余数部分由最后一个核处理
        uint32_t tail = totalLength % coreNum;
        if (GetBlockIdx() == coreNum - 1) {
            blockLength += tail;
        }

        xGm.SetGlobalBuffer((__gm__ half*)x + totalLength / coreNum * GetBlockIdx(), blockLength);
        zGm.SetGlobalBuffer((__gm__ half*)z + totalLength / coreNum * GetBlockIdx(), blockLength);

        tileLength = blockLength / tileNum;      // 每个tile长度
        tailTileLength = blockLength % tileNum;  // 核内余数块长度

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        // 主块：循环次数翻倍以开启double buffer
        int32_t loopCount = tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i, tileLength);
            Compute(i, tileLength);
            CopyOut(i, tileLength);
        }
        // 核内余数块
        if (tailTileLength > 0) {
            for (int32_t i = 0; i < BUFFER_NUM; i++) {
                CopyIn(tileNum * BUFFER_NUM + i, tailTileLength);
                Compute(tileNum * BUFFER_NUM + i, tailTileLength);
                CopyOut(tileNum * BUFFER_NUM + i, tailTileLength);
            }
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress, uint32_t calLength)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        // 从Global Memory搬运第progress块数据到Local Memory(UB)
        DataCopy(xLocal, xGm[progress * calLength], calLength);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress, uint32_t calLength)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        // 基础API：按元素做线性整流，calCount为参与计算的元素个数
        Relu(zLocal, xLocal, calLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress, uint32_t calLength)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * calLength], zLocal, calLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, zGm;

    uint32_t totalLength;    // 数据总长度
    uint32_t blockLength;    // 当前核处理的数据长度
    uint32_t tileNum;        // 核内tile数
    uint32_t tileLength;     // 每个tile的长度
    uint32_t tailTileLength; // 核内余数块长度
};

// 核函数入口：参数顺序为 输入、输出、workspace、tiling
extern "C" __global__ __aicore__ void relu_custom(GM_ADDR x, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ReluCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReluCustomTilingData, tilingData, tiling);
    KernelRelu op;
    op.Init(x, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

#ifndef __CCE_KT_TEST__
// Host侧调用封装
void relu_custom_do(uint32_t blockDim, void* l2ctrl, void* stream, uint8_t* x, uint8_t* z, uint8_t* workspace, uint8_t* tiling)
{
    relu_custom<<<blockDim, l2ctrl, stream>>>(x, z, workspace, tiling);
}
#endif
