/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Kernel 侧实现（Ascend C）
 *
 * AddCustom 算子对两个输入张量 x、y 执行逐元素加法，得到输出张量 z，即：
 *
 *     z = x + y
 *
 * 实现要点：
 *   - x、y、z 数据类型为 float16 (fp16)，数据格式 ND，shape 为 2 维 [N2, N1]；
 *   - 逐元素算子按 1 维展平处理，Host 侧 Tiling 将总元素量划分到各 AI Core，
 *     每个 AI Core 内部再按 tile 切分；
 *   - 采用 VECIN / VECOUT 双缓冲（BUFFER_NUM = 2）三级流水：搬入 -> 计算 -> 搬出，
 *     通过队列机制实现搬运与计算的重叠，提升向量计算单元利用率。
 */

#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

// 双缓冲队列数量：搬入 / 计算 / 搬出 三级流水
constexpr int32_t BUFFER_NUM = 2;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * 初始化函数：根据 Tiling 参数计算每核 / 每块数据量，
     * 绑定全局内存（GM）地址，并为各 Queue 分配 Local Memory（L1）。
     *
     * @param x           输入 x 的 GM 地址
     * @param y           输入 y 的 GM 地址
     * @param z           输出 z 的 GM 地址
     * @param totalLength 待计算数据的总元素个数（Host 侧 Tiling 计算）
     * @param tileNum     每个 AI Core 上数据的分块个数（Host 侧 Tiling 计算）
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(tileNum != 0 && "tile num can not be zero!");

        // 每个 AI Core 负责的总元素个数
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = tileNum;
        // 每个分块（每个缓冲）的元素个数
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        // 将全局内存地址映射到当前 AI Core 负责的区间
        // （ND 格式下 2 维张量按行优先连续排布，可直接按元素偏移寻址）
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * GetBlockIdx(), this->blockLength);

        // 通过 Pipe 内存管理对象为输入 / 输出 Queue 分配 Local Memory
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Y));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Z));
    }

    /**
     * 核心处理函数：按 "搬入 -> 计算 -> 搬出" 三级流水循环处理所有数据块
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
    // 搬入：将本块的 x、y 数据从 Global Memory 搬运到 Local Memory
    __aicore__ inline void CopyIn(int32_t progress)
    {
        // 从 Queue 中申请输入 Tensor
        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.AllocTensor<DTYPE_Y>();

        // 将 GlobalTensor 数据拷贝到 LocalTensor
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);

        // 将 LocalTensor 放入 VECIN Queue
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算：调用 AscendC::Add 完成本块逐元素加法 z = x + y
    __aicore__ inline void Compute(int32_t progress)
    {
        // 从 VECIN Queue 中取出输入 Tensor
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.DeQue<DTYPE_Y>();

        // 从 VECOUT Queue 中申请输出 Tensor
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.AllocTensor<DTYPE_Z>();

        // 调用 Add 接口计算 z = x + y
        Add(zLocal, xLocal, yLocal, this->tileLength);

        // 将结果放入 VECOUT Queue
        outQueueZ.EnQue<DTYPE_Z>(zLocal);

        // 释放输入 Tensor
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出：将本块计算结果从 Local Memory 搬运回 Global Memory
    __aicore__ inline void CopyOut(int32_t progress)
    {
        // 从 VECOUT Queue 中取出输出 Tensor
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.DeQue<DTYPE_Z>();

        // 将输出 Tensor 拷贝回 GlobalTensor
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);

        // 释放 LocalTensor
        outQueueZ.FreeTensor(zLocal);
    }

private:
    // Pipe 内存管理对象
    TPipe pipe;
    // 输入数据 Queue（VECIN）
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    // 输出数据 Queue（VECOUT）
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    // 输入 / 输出的 Global Memory 管理对象
    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;
    GlobalTensor<DTYPE_Z> zGm;
    // 每个 AI Core 负责的总元素个数
    uint32_t blockLength;
    // 每个 AI Core 上的分块个数
    uint32_t tileNum;
    // 每个分块（每个缓冲）的元素个数
    uint32_t tileLength;
};

/**
 * AddCustom 算子核函数入口
 *
 * 参数顺序固定为：输入、输出、workspace、tiling，不可调整。
 *
 * @param x         输入 x 的 GM 地址
 * @param y         输入 y 的 GM 地址
 * @param z         输出 z 的 GM 地址
 * @param workspace workspace 地址（本算子不使用）
 * @param tiling    Host 侧 Tiling 数据地址
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    // 获取 Host 侧传入的 Tiling 参数
    GET_TILING_DATA(tilingData, tiling);

    // 初始化算子类
    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);

    // 根据 TilingKey 选择实现分支（本算子仅有一条实现，TilingKey = 1）
    if (TILING_KEY_IS(1)) {
        // 完成算子实现的核心逻辑
        op.Process();
    }
}
