/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Kernel 侧实现（Ascend C）。
 *
 * 功能：z = x + y（逐元素加法）
 * 数据类型：float16；数据格式：ND；Shape：[N2, N1]
 *
 * 实现框架：双缓冲 + CopyIn / Compute / CopyOut 三段流水。
 */
#include "kernel_operator.h"

namespace {

// 双缓冲深度
constexpr int32_t BUFFER_NUM = 2;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化：记录参数并初始化 GM 与 TQue/TBuf。
     * @param x 输入张量 x 的全局地址
     * @param y 输入张量 y 的全局地址
     * @param z 输出张量 z 的全局地址
     * @param totalLength 张量总元素个数
     * @param tileNum 每个核循环处理的分片数
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        this->totalLength = totalLength;
        this->tileNum = tileNum;

        xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockIdx() * totalLength, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockIdx() * totalLength, totalLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockIdx() * totalLength, totalLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    // 主循环：流水线处理全部分片
    __aicore__ inline void Process()
    {
        int32_t loopCount = tileNum;
        for (int32_t i = 0; i < loopCount; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 搬入：GM -> UB
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * tileLength], tileLength);
        DataCopy(yLocal, yGm[progress * tileLength], tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算：z = x + y
    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, tileLength);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出：UB -> GM
    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * tileLength], zLocal, tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ;

    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> yGm;
    AscendC::GlobalTensor<half> zGm;

    uint32_t totalLength = 0;
    uint32_t tileNum = 0;
    // 每个分片处理的元素个数
    uint32_t tileLength = 4096;
};

} // namespace

/**
 * @brief AddCustom 核函数入口。
 * @param x 输入张量 x
 * @param y 输入张量 y
 * @param z 输出张量 z
 * @param tiling tiling 数据（由 Host 侧下发）
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}
