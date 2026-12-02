/**
 * @file add_custom.cpp
 * @brief add_custom 算子 kernel 实现（设备侧）
 *
 * 功能：对两个 float16 输入张量 x、y 执行逐元素加法：z = x + y
 * Shape：2 维 [N2, N1]，数据格式 ND
 *
 * 计算流程：
 *   CopyIn  —— 从 GlobalMemory 搬入分块数据到 LocalMemory（双缓冲）
 *   Compute —— 矢量加法 Add(zLocal, xLocal, yLocal)
 *   CopyOut —— 将结果从 LocalMemory 搬回 GlobalMemory
 */
#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2; // 双缓冲深度，用于流水并行

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化：按核切分数据并分配 LocalMemory 缓冲
     * @param x 输入张量 x 的全局地址
     * @param y 输入张量 y 的全局地址
     * @param z 输出张量 z 的全局地址
     * @param totalLength 张量元素总数 N2 * N1
     * @param tileNum 每个核内部循环搬运/计算的次数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength / GetBlockNum(); // 每个 AI Core 处理的元素数
        this->tileNum = tileNum;
        this->tileLength = this->blockLength / tileNum;  // 每次循环处理的元素数

        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * this->blockLength, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * this->blockLength, this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockIdx() * this->blockLength, this->blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < this->tileNum; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        // z = x + y，按元素执行矢量加法
        Add(zLocal, xLocal, yLocal, this->tileLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm, yGm, zGm;
    uint32_t blockLength = 0; // 单核处理的元素数
    uint32_t tileNum = 0;     // 单核内循环次数
    uint32_t tileLength = 0;  // 单次搬运/计算的元素数
};

/**
 * @brief add_custom 算子入口
 * @param x 输入张量 x（float16, ND, [N2, N1]）
 * @param y 输入张量 y（float16, ND, [N2, N1]）
 * @param z 输出张量 z（float16, ND, [N2, N1]）
 * @param workspace 工作空间（本算子未使用）
 * @param tiling 由主机侧 TilingFunc 下发的 tiling 数据
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}
