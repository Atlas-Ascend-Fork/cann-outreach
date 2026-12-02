/**
 * @file relu.cpp
 * @brief Relu 算子 Kernel 侧实现（Ascend C 矢量编程）
 *
 * 计算逻辑：y = max(x, 0)，逐元素计算，float16，ND 格式
 * 流水结构：CopyIn（GM->UB） -> Compute（Max 向量指令） -> CopyOut（UB->GM）
 * 采用 BUFFER_NUM 双缓冲，隐藏搬入搬出耗时
 */
#include "kernel_operator.h"
#include "relu_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 双缓冲

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    // 初始化函数，完成内存初始化相关操作
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileNum)
    {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(tileNum != 0 && "tile num can not be zero!");

        // 每个 AI Vector Core 处理的数据量（Host 侧已均分）
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = tileNum;
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        // 设置各核的全局内存起始偏移
        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockLength * GetBlockIdx(), this->blockLength);

        // 通过 Pipe 内存管理对象为输入输出 Queue 分配内存
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    // 核心处理函数：三级流水 CopyIn -> Compute -> CopyOut
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();

        // 核心计算：y = max(x, 0)，float16 标量 0 与输入逐元素比较求最大值
        const half zero(0.0);
        Max(yLocal, xLocal, zero, this->tileLength);

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm[progress * this->tileLength], yLocal, this->tileLength);
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;   // 输入队列
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY; // 输出队列
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileLength;
};

// 核函数：参数顺序为 输入、输出、workspace、tiling
extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling); // 获取 Host 侧传入的 Tiling 参数
    KernelRelu op;
    op.Init(x, y, tiling_data.totalLength, tiling_data.tileNum);
    op.Process();
}
