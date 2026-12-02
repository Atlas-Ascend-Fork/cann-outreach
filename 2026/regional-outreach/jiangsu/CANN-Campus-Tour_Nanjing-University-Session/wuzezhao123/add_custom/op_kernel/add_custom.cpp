/**
 * @file add_custom.cpp
 *
 * add_custom 算子 Kernel 侧实现（Ascend C）。
 * 功能: z = x + y，对两个输入张量逐元素相加。
 * 支持规格: 2 维 Shape [N2, N1]，数据类型 float16，数据格式 ND。
 *
 * 数据流:
 *   GM --(DataCopy)--> L1/UB 输入队列 --(Add 向量计算)--> L1/UB 输出队列 --(DataCopy)--> GM
 *
 * 并行策略:
 *   数据总量按 AI Core 数量（Host 侧 TilingFunc 中设置）均分，
 *   余数分配给前几个 Core；每个 Core 再按 TILE_LENGTH 切分为多个 Block，
 *   末块长度不足 TILE_LENGTH 时按实际长度处理（tail 处理）。
 */
#include "kernel_operator.h"

#include "../op_host/add_custom_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t BUFFER_NUM = 2;        // 双缓冲数量（流水线深度）
constexpr uint32_t TILE_LENGTH = 1024;   // 每个 Block 搬运/计算的数据量（元素个数）
}  // namespace

/**
 * @brief add_custom 核函数
 */
class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    /**
     * @brief 绑定全局内存地址并初始化本地缓冲
     * @param x 输入张量 x 的全局地址
     * @param y 输入张量 y 的全局地址
     * @param z 输出张量 z 的全局地址
     * @param start 本 AI Core 负责区间的起始偏移（元素个数）
     * @param len 本 AI Core 负责区间的长度（元素个数）
     */
    __aicore__ inline void Init(__gm__ half *x, __gm__ half *y, __gm__ half *z,
                                uint32_t start, uint32_t len)
    {
        this->len = len;
        this->blockCount = (len + TILE_LENGTH - 1) / TILE_LENGTH;

        // 绑定全局内存（从本 Core 负责的区间起始处）
        xGm.SetGlobalBuffer(x + start, len);
        yGm.SetGlobalBuffer(y + start, len);
        zGm.SetGlobalBuffer(z + start, len);

        // 初始化本地缓冲: 每队列 BUFFER_NUM 个 Block，单 Block 容纳 TILE_LENGTH 个 half 元素
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(half));
    }

    /**
     * @brief 主循环: 逐 Block 搬运、计算、写回
     */
    __aicore__ inline void Process()
    {
        if (this->len == 0) {
            return;
        }
        for (uint32_t i = 0; i < this->blockCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    /**
     * @brief 计算第 i 个 Block 的实际长度（末块可能不足 TILE_LENGTH）
     */
    __aicore__ inline uint32_t CurLen(uint32_t i)
    {
        uint32_t remain = this->len - i * TILE_LENGTH;
        return (remain < TILE_LENGTH) ? remain : TILE_LENGTH;
    }

    /**
     * @brief GM -> 本地（搬运第 i 个 Block 的输入数据）
     */
    __aicore__ inline void CopyIn(uint32_t i)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[i * TILE_LENGTH], CurLen(i));
        DataCopy(yLocal, yGm[i * TILE_LENGTH], CurLen(i));
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    /**
     * @brief 向量计算: z = x + y
     */
    __aicore__ inline void Compute(uint32_t i)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, CurLen(i));
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    /**
     * @brief 本地 -> GM（写回第 i 个 Block 的结果数据）
     */
    __aicore__ inline void CopyOut(uint32_t i)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[i * TILE_LENGTH], zLocal, CurLen(i));
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;   // 输入 x 的本地队列
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueY;   // 输入 y 的本地队列
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ; // 输出 z 的本地队列
    GlobalTensor<half> xGm;  // 输入 x 的全局张量
    GlobalTensor<half> yGm;  // 输入 y 的全局张量
    GlobalTensor<half> zGm;  // 输出 z 的全局张量
    uint32_t len;          // 本 Core 负责区间的长度
    uint32_t blockCount;   // 本 Core 的 Block 数量
};

/**
 * @brief 核函数入口
 *
 * @param x 输入张量 x 的全局地址
 * @param y 输入张量 y 的全局地址
 * @param z 输出张量 z 的全局地址
 * @param workspace workspace 地址（本算子未使用）
 * @param tiling Tiling 数据地址
 */
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                                 __gm__ uint8_t *z, __gm__ uint8_t *workspace,
                                                 __gm__ uint8_t *tiling)
{
    InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 tiling 参数为结构体实例

    // 按 AI Core 均分数据总量，余数分配给前几个 Core
    uint32_t totalLength = tilingData.totalLength;
    uint32_t coreNum = GetBlockNum();
    uint32_t blockIdx = GetBlockIdx();

    uint32_t baseLen = (coreNum > 0) ? (totalLength / coreNum) : totalLength;
    uint32_t rem = (coreNum > 0) ? (totalLength % coreNum) : 0;
    uint32_t len = baseLen + ((blockIdx < rem) ? 1 : 0);
    uint32_t start = (coreNum > 0)
                         ? (blockIdx * baseLen + ((blockIdx < rem) ? blockIdx : rem))
                         : 0;

    KernelAddCustom op;
    op.Init((__gm__ half *)x, (__gm__ half *)y, (__gm__ half *)z, start, len);
    op.Process();

    PipeBarrier<PIPE_ALL>();
}
