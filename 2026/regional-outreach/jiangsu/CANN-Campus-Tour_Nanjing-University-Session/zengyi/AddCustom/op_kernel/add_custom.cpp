/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现
 *
 * 功能：对两个 float16 输入张量 x、y 执行逐元素加法，输出 z = x + y。
 * 数据格式：ND（2 维，如 [N2, N1]）
 * 流程：CopyIn（GM -> UB） -> Compute（向量加法） -> CopyOut（UB -> GM）三级流水
 */

#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

// 双缓冲，用于流水并行
constexpr int32_t BUFFER_NUM = 2;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化函数，完成内存初始化相关操作
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        // 每个核上总计算数据大小
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = tileNum;
        ASSERT(tileNum != 0 && "tile num can not be zero!");
        // 每个分块大小（除以 BUFFER_NUM 是因为双缓冲占用两倍队列深度）
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        // 获取当前核处理数据的起始地址
        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockLength * GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->blockLength * GetBlockIdx(), this->blockLength);

        // 通过 Pipe 内存管理对象为输入输出 Queue 分配内存（单位：字节）
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    // 核心处理函数：CopyIn -> Compute -> CopyOut 三级流水
    __aicore__ inline void Process()
    {
        // 循环次数需要翻倍，因为开启了双缓冲
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 搬入函数：Global Memory -> Local Memory(UB)
    __aicore__ inline void CopyIn(int32_t progress)
    {
        // 从 Queue 中分配输入 Tensor
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        // 将 GlobalTensor 数据拷贝到 LocalTensor
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        // 将 LocalTensor 放入 VECIN 的 Queue 中
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算函数：执行向量加法 z = x + y
    __aicore__ inline void Compute(int32_t progress)
    {
        // 将 Tensor 从队列中取出，用于后续计算
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        // 从 Queue 中分配输出 Tensor
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        // 调用向量加法接口进行逐元素计算
        Add(zLocal, xLocal, yLocal, this->tileLength);
        // 将计算结果 LocalTensor 放入 VECOUT 的 Queue 中
        outQueueZ.EnQue<half>(zLocal);
        // 释放输入 Tensor
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出函数：Local Memory(UB) -> Global Memory
    __aicore__ inline void CopyOut(int32_t progress)
    {
        // 从 VECOUT 的 Queue 中取出输出 Tensor
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        // 将输出 Tensor 拷贝到 GlobalTensor 中
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        // 将不再使用的 LocalTensor 释放
        outQueueZ.FreeTensor(zLocal);
    }

private:
    // Pipe 内存管理对象
    TPipe pipe;
    // 输入数据 Queue 队列管理对象，QuePosition 为 VECIN
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    // 输出数据 Queue 队列管理对象，QuePosition 为 VECOUT
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    // 管理输入输出 Global Memory 内存地址的对象
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    // 每个核上总计算数据大小
    uint32_t blockLength;
    // 每个核上总计算数据分块个数
    uint32_t tileNum;
    // 每个分块大小
    uint32_t tileLength;
};

/**
 * @brief add_custom 核函数（入口函数）
 *
 * 参数顺序与算子原型定义中输入输出的声明顺序一致（x, y, z），后跟 workspace 和 tiling
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    // 获取 Host 侧传入的 Tiling 参数
    GET_TILING_DATA(tilingData, tiling);
    // 初始化算子类
    KernelAdd op;
    // 算子类的初始化函数，完成内存初始化相关工作
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    if (TILING_KEY_IS(1)) {
        // 完成算子实现的核心逻辑
        op.Process();
    }
}
