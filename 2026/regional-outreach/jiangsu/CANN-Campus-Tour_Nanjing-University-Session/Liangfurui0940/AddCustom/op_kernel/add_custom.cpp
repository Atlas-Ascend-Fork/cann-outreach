/**
 * @file add_custom.cpp
 * @brief add_custom 算子核函数（Kernel）实现：z = x + y（逐元素加法）
 *
 * 采用 Ascend C 向量编程范式（TPipe + TQue 流水线）：
 *   CopyIn  —— 将 x、y 从 Global Memory 搬到 Local Memory 并入队
 *   Compute —— 出队后调用 Add 完成逐元素加法，结果入队
 *   CopyOut —— 出队后将结果搬回 Global Memory
 *
 * 多核并行：Host 侧 Tiling 通过 SetSimdNumBlocks 指定核数，Kernel 侧
 * 按 GetBlockIdx() 对 Global Memory 做偏移切分，每个核处理 1/核数 的数据。
 * 双缓冲（BUFFER_NUM = 2）：搬数与计算流水并行，提升吞吐。
 *
 * 数据类型：float16（half）；数据格式：ND（连续排布，按总元素数一维展开计算）。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 双缓冲数，用于搬运/计算流水并行

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化：计算单核分块参数，设置 Global Memory 地址偏移，分配队列内存
     * @param x/y/z      输入/输出张量 Global Memory 地址
     * @param totalLength 数据总长度（元素数）
     * @param tileNum     单核分块数量
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength / GetBlockNum();  // 每个核处理的数据长度
        this->tileNum = tileNum;
        // 单核每个分块长度：blockLength 再按 tileNum、BUFFER_NUM 细分
        this->tileLength = blockLength / tileNum / BUFFER_NUM;

        // 各核按 GetBlockIdx() 做地址偏移，实现多核并行
        xGm.SetGlobalBuffer((__gm__ half *)x + blockLength * GetBlockIdx(), blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + blockLength * GetBlockIdx(), blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + blockLength * GetBlockIdx(), blockLength);

        // TPipe 为队列分配 Local Memory，单位为字节
        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    /**
     * @brief 核心处理：按分块循环执行 搬运进 -> 计算 -> 搬运出
     */
    __aicore__ inline void Process()
    {
        // 双缓冲下循环次数需乘以 BUFFER_NUM
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // CopyIn：将第 progress 块输入从 Global Memory 搬入 Local Memory 并入队
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // Compute：出队输入张量，调用 Add API 完成逐元素加法，结果入队
    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, this->tileLength);

        outQueueZ.EnQue(zLocal);
        inQueueX.FreeTensor(xLocal);  // 释放输入张量供复用
        inQueueY.FreeTensor(yLocal);
    }

    // CopyOut：出队结果张量，搬回 Global Memory 并释放
    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

    TPipe pipe;                                  // 流水资源管理对象
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;  // 输入 x 队列（VECIN）
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueY;  // 输入 y 队列（VECIN）
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ; // 输出 z 队列（VECOUT）
    GlobalTensor<half> xGm;  // 输入 x 的 Global Memory 管理对象
    GlobalTensor<half> yGm;  // 输入 y 的 Global Memory 管理对象
    GlobalTensor<half> zGm;  // 输出 z 的 Global Memory 管理对象
    uint32_t blockLength;    // 每个核处理的数据长度（元素数）
    uint32_t tileNum;        // 每个核划分的数据块总数
    uint32_t tileLength;     // 每个数据块长度（元素数）
};

/**
 * @brief 算子核函数入口
 * 参数顺序固定为：输入、输出、workspace、tiling（框架要求，不可调整）
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    PipeBarrier<PIPE_ALL>();  // 等待所有流水任务完成
}
