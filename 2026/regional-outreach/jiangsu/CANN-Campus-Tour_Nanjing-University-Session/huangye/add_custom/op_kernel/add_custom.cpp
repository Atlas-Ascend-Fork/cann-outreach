/**
 * add_custom 算子 Kernel 实现（Ascend C）
 *
 * 功能：对两个 float16 输入张量 x、y 执行逐元素加法，输出 z = x + y。
 * 形状：2 维 [N2, N1]，数据格式 ND，数据类型 float16。
 */

#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2; // 双缓冲：每级流水使用2个缓冲块，提高搬运与计算并行度

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    /**
     * 初始化：解析输入参数，设置 GlobalMemory（GM）与 LocalMemory（VECIN/VECOUT）缓冲
     * @param x,y    输入张量 GM 地址
     * @param z      输出张量 GM 地址
     * @param totalLength 张量总元素个数 = N2 * N1
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength)
    {
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = totalLength / GetBlockNum() / TILE_LENGTH;

        // 设置 GM 上的源/目的地址
        xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + this->blockLength * GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + this->blockLength * GetBlockIdx(), this->blockLength);

        // 为 L1/LocalMemory 上的 x/y/z 开辟 pipe 缓冲：每个 BUFFER_NUM 块，每块 TILE_LENGTH 个 half
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(half));
    }

    // 核心执行入口：按 tile 逐块搬入 -> 计算 -> 搬出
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
        DataCopy(xLocal, xGm[progress * TILE_LENGTH], TILE_LENGTH);
        DataCopy(yLocal, yGm[progress * TILE_LENGTH], TILE_LENGTH);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        // 逐元素加法：z = x + y
        Add(zLocal, xLocal, yLocal, TILE_LENGTH);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * TILE_LENGTH], zLocal, TILE_LENGTH);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    static constexpr uint32_t TILE_LENGTH = 1024; // 每次计算搬运的元素个数，需为8的倍数（float16对齐）

    TPipe pipe; // 管理内存分配的管道
    GlobalTensor<half> xGm, yGm, zGm;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;

    uint32_t blockLength; // 每个AI Core处理的数据量（元素个数）
    uint32_t tileNum;     // 每个AI Core需要循环处理的tile次数
};

/**
 * 算子入口函数（由 Host 侧通过 add_custom 算子原型调用）
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    // 从 tiling 结构中解析张量总长度（与 Host 侧约定的内存布局保持一致）
    uint32_t totalLength = *((__gm__ uint32_t *)tiling);
    KernelAddCustom op;
    op.Init(x, y, z, totalLength);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}

#ifndef __CCE_KT_TEST__
// NPU 模式下的核心调用入口（由 ACL/Golden C 工具链触发）
#else
// CPU 调试模式
#include "tikicpulib.h"

extern "C" void kernel_main(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    add_custom(x, y, z, tiling);
}
#endif
