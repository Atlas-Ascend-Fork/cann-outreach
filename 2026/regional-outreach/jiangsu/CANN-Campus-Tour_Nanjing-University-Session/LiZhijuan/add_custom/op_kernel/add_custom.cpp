/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Kernel 侧实现（Ascend C 矢量编程范式）
 *
 * 功能：z = x + y（对两个输入张量执行逐元素加法）
 * 输入：x, y —— 2 维张量 [N2, N1]，float16，ND 格式
 * 输出：z    —— 与输入同 shape、同数据类型、同格式
 *
 * 实现说明：
 * 1. ND 格式下数据在 Global Memory 上按行连续存放，2 维张量 [N2, N1]
 *    可视为长度为 N2 * N1 的一维 float16 序列处理，天然支持任意 2 维 shape；
 * 2. 采用「多核并行 + 核内分块（Tiling）+ 双缓冲（Double Buffer）」三级流水：
 *    CopyIn（GM -> UB） -> Compute（Add 矢量计算） -> CopyOut（UB -> GM）。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

namespace {
constexpr uint32_t BUFFER_NUM = 2;     // 每个队列的 Tensor 个数，2 表示开启 double buffer
constexpr uint32_t TILE_LENGTH = 2048; // 单块处理的元素个数（float16 下为 4KB）
} // namespace

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    // 初始化：多核数据切分 + UB 内存分配
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
    {
        this->totalLength = totalLength;

        // 多核切分：按块号均分总数据量，乘除法精确处理余数，
        // 保证任意 shape、任意核数下各核区间不重不漏
        uint32_t blockNum = GetBlockNum();
        uint32_t blockIdx = GetBlockIdx();
        this->start = totalLength * blockIdx / blockNum;
        this->end = totalLength * (blockIdx + 1) / blockNum;

        // 为输入输出 Queue 分配 UB 内存，单位为字节
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(half));

        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y, totalLength);
        zGm.SetGlobalBuffer((__gm__ half *)z, totalLength);
    }

    // 核心处理函数：对本核负责的 [start, end) 区间按块流水处理
    __aicore__ inline void Process()
    {
        for (uint32_t offset = start; offset < end; offset += TILE_LENGTH) {
            uint32_t len = (end - offset < TILE_LENGTH) ? (end - offset) : TILE_LENGTH;
            CopyIn(offset, len);
            Compute(len);
            CopyOut(offset, len);
        }
    }

private:
    // 搬入：从 Global Memory 搬运第 offset 块数据至 Local Memory（UB）
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[offset], len);
        DataCopy(yLocal, yGm[offset], len);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算：zLocal = xLocal + yLocal
    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, len);
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出：将计算结果从 UB 搬回 Global Memory
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[offset], zLocal, len);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;                                        // Pipe 内存管理对象
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;      // 输入 x 队列（VECIN）
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueY;      // 输入 y 队列（VECIN）
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ;     // 输出 z 队列（VECOUT）
    GlobalTensor<half> xGm;                            // 输入 x Global Memory 管理对象
    GlobalTensor<half> yGm;                            // 输入 y Global Memory 管理对象
    GlobalTensor<half> zGm;                            // 输出 z Global Memory 管理对象
    uint32_t totalLength;                              // 总元素个数 N2 * N1
    uint32_t start;                                    // 本核处理区间的起始下标
    uint32_t end;                                      // 本核处理区间的结束下标（不含）
};

// 核函数定义
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    // 反序列化 Host 侧传入的 Tiling 参数
    GET_TILING_DATA(tilingData, tiling);
    // 该算子为纯矢量计算，仅启动 AI Core 上的 Vector 核
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
// NPU 侧直调入口：Host 应用通过该函数以 <<<>>> 内核调用符启动算子
void add_custom_do(uint32_t blockDim, void *stream, uint8_t *x, uint8_t *y, uint8_t *z, uint8_t *workspace,
                   uint8_t *tiling)
{
    add_custom<<<blockDim, nullptr, stream>>>(x, y, z, workspace, tiling);
}
#endif
