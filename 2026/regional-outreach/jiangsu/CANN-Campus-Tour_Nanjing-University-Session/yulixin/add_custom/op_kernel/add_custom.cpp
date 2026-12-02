/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 对两个 2 维 [N2, N1]、float16、ND 格式的输入张量 x、y 执行逐元素加法，
 * 输出同形状张量 z，即 z = x + y。
 *
 * 编程范式：矢量（Vector）编程。采用 MTE2（GM->UB）/ VEC（Add）/
 * MTE3（UB->GM）三级流水，队列 BUFFER_NUM 双缓冲提升并行度。
 */
#include "kernel_operator.h"

#include "add_custom_tiling.h"  // Tiling 数据结构，位于 op_host/（构建时经 -I 加入头文件搜索路径）

constexpr int32_t BUFFER_NUM = 2;  // 每个队列的双缓冲 tensor 数量

/**
 * 逐元素加法算子实现类：CopyIn -> Compute -> CopyOut 三段流水
 */
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * 初始化：按 Tiling 参数切分数据，并为本核分配 GM/UB 资源
     * @param x, y, z     三张量的 Global Memory 起始地址
     * @param totalLength 总元素个数
     * @param tileNum     每个核上数据的分块数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        // 每个 AIV 核处理的数据量；当前核处理 [blockIdx * blockLength, +blockLength) 区间
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // 每个分块的元素个数（双缓冲将每块再对半拆分）
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        xGm.SetGlobalBuffer((__gm__ AscendC::Half *)x + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
        yGm.SetGlobalBuffer((__gm__ AscendC::Half *)y + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);
        zGm.SetGlobalBuffer((__gm__ AscendC::Half *)z + this->blockLength * AscendC::GetBlockIdx(),
                            this->blockLength);

        // 为输入/输出队列分配 UB 内存
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(AscendC::Half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(AscendC::Half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(AscendC::Half));
    }

    /**
     * 核心处理流程：按分块数循环执行搬入、计算、搬出
     */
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
    // MTE2 阶段：Global Memory -> Unified Buffer
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<AscendC::Half> xLocal = inQueueX.AllocTensor<AscendC::Half>();
        AscendC::LocalTensor<AscendC::Half> yLocal = inQueueY.AllocTensor<AscendC::Half>();
        AscendC::DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        AscendC::DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // VEC 阶段：z = x + y
    __aicore__ inline void Compute(int32_t progress)
    {
        AscendC::LocalTensor<AscendC::Half> xLocal = inQueueX.DeQue<AscendC::Half>();
        AscendC::LocalTensor<AscendC::Half> yLocal = inQueueY.DeQue<AscendC::Half>();
        AscendC::LocalTensor<AscendC::Half> zLocal = outQueueZ.AllocTensor<AscendC::Half>();
        AscendC::Add(zLocal, xLocal, yLocal, this->tileLength);
        outQueueZ.EnQue<AscendC::Half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // MTE3 阶段：Unified Buffer -> Global Memory
    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<AscendC::Half> zLocal = outQueueZ.DeQue<AscendC::Half>();
        AscendC::DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX;    // x 搬入队列
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueY;    // y 搬入队列
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;  // z 搬出队列
    AscendC::GlobalTensor<AscendC::Half> xGm;
    AscendC::GlobalTensor<AscendC::Half> yGm;
    AscendC::GlobalTensor<AscendC::Half> zGm;
    uint32_t blockLength;  // 每个核处理的数据量（元素个数）
    uint32_t tileNum;      // 每个核的分块数
    uint32_t tileLength;   // 每个分块的元素个数
};

/**
 * 核函数入口：参数按“输入、输出、workspace、tiling”的顺序排列
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化 Host 侧下发的 Tiling 参数

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}
