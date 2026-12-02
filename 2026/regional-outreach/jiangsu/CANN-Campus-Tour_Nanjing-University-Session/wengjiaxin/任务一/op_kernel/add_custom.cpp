/**
 * @file add_custom.cpp
 *
 * add_custom 算子 Kernel 侧实现（Ascend C 编程语言）
 *
 * 算子定义：
 *   - 算子名称（OpType）：AddCustom，核函数名 add_custom
 *   - 数学公式：z = x + y（逐元素加法）
 *   - 输入：  x, y  shape [N2, N1]，float16，ND
 *   - 输出：  z     shape [N2, N1]，float16，ND
 *
 * 实现方案（矢量编程范式，三级流水）：
 *   1) 多核并行：总数据平均切分到 GetBlockNum() 个 AI Core，
 *      每个 Core 负责一段 blockLength 长度的数据；
 *   2) 单核分块（Tiling）：每个 Core 上的数据再切分为 tileNum 块，
 *      每块 tileLength 个元素；
 *   3) 双缓冲：BUFFER_NUM = 2，CopyIn / Compute / CopyOut 三级流水，
 *      使数据搬运与矢量计算并行执行。
 *   说明：本算子为逐元素运算，ND 格式在内存上连续（N1 维为连续维），
 *   因此可将 2D 张量 [N2, N1] 视为 totalLength = N2 * N1 个元素的一维
 *   数组处理，无需按行做特殊处理。
 */
#include "kernel_operator.h"

// 自定义算子工程构建时，DTYPE_X/DTYPE_Y/DTYPE_Z 由构建系统根据算子原型
// 注入（float16 -> half）；下面的默认定义保证核函数文件也可以脱离工程
// 被 ccec_compiler 单独编译（如 CPU 仿真、Kernel 直调场景）。
#ifndef DTYPE_X
#define DTYPE_X half
#endif
#ifndef DTYPE_Y
#define DTYPE_Y half
#endif
#ifndef DTYPE_Z
#define DTYPE_Z half
#endif

constexpr int32_t BUFFER_NUM = 2; // tensor num for each queue（双缓冲）

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * 初始化函数：完成多核数据切分与 UB（Local Memory）分配
     *
     * @param x 输入张量 x 在 GM 上的地址
     * @param y 输入张量 y 在 GM 上的地址
     * @param z 输出张量 z 在 GM 上的地址
     * @param totalLength 待处理数据总长度（元素个数，N2 * N1）
     * @param tileNum 每个 Core 切分的数据块个数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        // blockLength：本核需要计算的数据长度（总长度 / 核数）
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // tileLength：每个数据块的长度（单核数据按 tileNum 切块，
        // 因双缓冲实际再切分为 2 份）
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        // 多核并行：每个核从自己的起始位置开始，只处理本核负责的数据段
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);

        // TPipe 为各 Queue 分配 Local Memory，单位：Bytes
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Y));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Z));
    }

    /**
     * 核心处理函数：通过 CopyIn -> Compute -> CopyOut 三级流水完成计算
     */
    __aicore__ inline void Process()
    {
        // loop count need to be doubled, due to double buffer
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        // tiling strategy, pipeline parallel
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    /**
     * 搬入：将第 progress 块数据从 GM 经 DataCopy 搬运到 UB，
     * 并 EnQue 入 VECIN Queue
     */
    __aicore__ inline void CopyIn(int32_t progress)
    {
        // alloc tensor from queue memory
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = inQueueY.AllocTensor<DTYPE_Y>();
        // copy progress_th tile from global tensor to local tensor
        AscendC::DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        AscendC::DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        // enque input tensors to VECIN queue
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    /**
     * 计算：从 VECIN Queue 取出数据，调用矢量加法接口 z = x + y，
     * 结果 EnQue 入 VECOUT Queue
     */
    __aicore__ inline void Compute(int32_t progress)
    {
        // deque input tensors from VECIN queue
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = inQueueY.DeQue<DTYPE_Y>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = outQueueZ.AllocTensor<DTYPE_Z>();
        // call Add instr for computation: z = x + y
        AscendC::Add(zLocal, xLocal, yLocal, this->tileLength);
        // enque the output tensor to VECOUT queue
        outQueueZ.EnQue<DTYPE_Z>(zLocal);
        // free input tensors for reuse
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    /**
     * 搬出：从 VECOUT Queue 取出结果，经 DataCopy 搬回 GM
     */
    __aicore__ inline void CopyOut(int32_t progress)
    {
        // deque output tensor from VECOUT queue
        AscendC::LocalTensor<DTYPE_Z> zLocal = outQueueZ.DeQue<DTYPE_Z>();
        // copy progress_th tile from local tensor to global tensor
        AscendC::DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        // free output tensor for reuse
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe; // TPipe 内存管理对象
    // 输入数据 Queue：VECIN，深度 = 缓冲个数
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    // 输出数据 Queue：VECOUT，深度 = 缓冲个数
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    // GM 内存地址管理对象：x、y 为输入，z 为输出
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockLength; // 本核计算的数据长度（元素个数）
    uint32_t tileNum;     // 每个 Core 的数据块个数
    uint32_t tileLength;  // 每个数据块的长度（元素个数）
};

/**
 * 核函数入口
 *
 * @param x 输入张量 x 在 GM 上的地址
 * @param y 输入张量 y 在 GM 上的地址
 * @param z 输出张量 z 在 GM 上的地址
 * @param workspace 工作空间（本算子未使用）
 * @param tiling Host 侧传入的 Tiling 参数地址
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    // 获取 Host 侧传入的 Tiling 参数
    GET_TILING_DATA(tiling_data, tiling);
    KernelAdd op;
    op.Init(x, y, z, tiling_data.totalLength, tiling_data.tileNum);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
// 核函数直调接口（用于 CPU 仿真验证 / NPU Kernel 直调）
void add_custom_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *x, uint8_t *y, uint8_t *z,
                   uint8_t *workspace, uint8_t *tiling)
{
    add_custom<<<blockDim, l2ctrl, stream>>>(x, y, z, workspace, tiling);
}
#endif
