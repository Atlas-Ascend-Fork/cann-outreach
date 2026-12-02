/**
 * add_custom 算子 Kernel 侧实现 (Ascend C)
 * 功能: z = x + y (逐元素加法)
 * x, y, z 均为 float16, shape 为 [N1, N2], 格式为 ND
 */

#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t TILE_LENGTH = 32 * 1024;  // 与 Host 侧 TilingFunc 保持一致

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    // 初始化: 设置全局内存指针与流水线资源
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = tileNum;
        this->tileLength = this->blockLength / tileNum;

        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * this->blockLength, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * this->blockLength, this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockIdx() * this->blockLength, this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    // 主流程: 双缓冲循环搬运-计算
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 搬入: 从全局内存搬运一个 tile 到队列
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算: 逐元素相加
    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, this->tileLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出: 把计算结果写回全局内存
    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, 2> outQueueZ;
    GlobalTensor<half> xGm, yGm, zGm;
    uint32_t blockLength;  // 单核处理的数据量
    uint32_t tileNum;      // 单核分块数
    uint32_t tileLength;   // 单块数据量
};

/**
 * Kernel 入口
 * extern "C" 保证符号不被 C++ 编译器改写
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    KernelAddCustom op;
    AddCustomTilingData tilingData;
    auto tilingPtr = (__gm__ AddCustomTilingData *)tiling;
    tilingData.totalLength = tilingPtr->totalLength;
    tilingData.tileNum = tilingPtr->tileNum;
    tilingData.blockDims = tilingPtr->blockDims;

    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}

#ifndef __CCE_KT_TEST__
// 供 CANN 框架调用的内核入口
extern "C" __global__ __aicore__ void add_custom_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    add_custom(x, y, z, tiling);
}
#endif
