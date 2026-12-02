/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现
 *
 * 对输入 x、y 执行逐元素加法 z = x + y（float16 / ND）。
 * 流程：CopyIn（GM -> Local）-> Compute（Add）-> CopyOut（Local -> GM），
 * 使用 double buffer（BUFFER_NUM = 2）流水隐藏搬运时延。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2; // 队列深度，double buffer

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化：计算核内分块，绑定 GlobalTensor，分配 Local 内存
     * @param x 输入张量 x 的 GM 地址
     * @param y 输入张量 y 的 GM 地址
     * @param z 输出张量 z 的 GM 地址
     * @param totalLength 张量元素总数
     * @param tileNum 核内切分次数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = tileNum;
        // 每个 tile 的长度，由 Host 侧 Tiling 保证整除
        this->tileLength = this->blockLength / this->tileNum;

        uint32_t blockIdx = GetBlockIdx();
        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * blockIdx,
                            this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockLength * blockIdx,
                            this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->blockLength * blockIdx,
                            this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    /**
     * @brief 主处理流程：CopyIn -> Compute -> CopyOut 循环
     */
    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < this->tileNum; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    /**
     * @brief 将一个 tile 的 x、y 从 GlobalMemory 搬入 LocalMemory
     */
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    /**
     * @brief 执行逐元素加法 z = x + y
     */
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

    /**
     * @brief 将一个 tile 的计算结果从 LocalMemory 搬回 GlobalMemory
     */
    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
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

    uint32_t blockLength = 0; // 当前 AI Core 处理的元素数
    uint32_t tileNum = 0;     // 核内切分次数
    uint32_t tileLength = 0;  // 每个 tile 的元素数
};

/**
 * @brief 算子入口函数
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}
