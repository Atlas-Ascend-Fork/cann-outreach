/**
 * @file add_custom.cpp
 * @brief AddCustom 算子核函数实现（Kernel 侧）
 *
 * 对两个 float16、ND 格式的二维张量 x、y 执行逐元素加法：z = x + y。
 * 采用"搬入(CopyIn) - 计算(Compute) - 搬出(CopyOut)"三级流水，
 * 并通过双缓冲（BUFFER_NUM = 2）掩盖数据搬运耗时。
 */
#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2; // 双缓冲，用于掩盖搬运时延

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化函数，完成全局内存映射与 Local 内存分配
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength / AscendC::GetBlockNum(); // 每个核上总计算数据大小
        this->tileNum = tileNum;                                  // 每个核上数据分块个数
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM; // 每个分块大小

        // 将当前核负责的全局内存片段映射到 GlobalTensor
        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);

        // 为输入输出 Queue 分配 Local Memory（Unified Buffer）
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    // 核心处理函数，循环执行三级流水任务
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
    // 搬入：Global Memory -> Local Memory
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        AscendC::DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        AscendC::DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算：z = x + y
    __aicore__ inline void Compute(int32_t progress)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        AscendC::LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        AscendC::Add(zLocal, xLocal, yLocal, this->tileLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出：Local Memory -> Global Memory
    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        AscendC::DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;                                  // 内存管理对象
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY; // 搬入队列
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ;         // 搬出队列
    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> yGm;
    AscendC::GlobalTensor<half> zGm;
    uint32_t blockLength = 0; // 每个核上总计算数据大小
    uint32_t tileNum = 0;     // 每个核上总计算数据分块个数
    uint32_t tileLength = 0;  // 每个分块大小
};

// 核函数入口，由 Host 侧通过单算子 API 发起调用
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling); // 获取 Host 侧传入的 Tiling 参数
    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}
