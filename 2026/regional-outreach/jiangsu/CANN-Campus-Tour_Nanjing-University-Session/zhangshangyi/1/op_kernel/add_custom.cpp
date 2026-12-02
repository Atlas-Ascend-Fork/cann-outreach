/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现（Ascend C，AI Core / AIV 矢量计算）。
 *
 *        数学公式：z = x + y
 *        数据类型：float16 (half)，数据格式：ND，Shape：[N2, N1]
 *
 *        实现思路：
 *          - ND 格式在 GM 中行优先连续排布，二维张量展平为一维；
 *          - Host 侧 Tiling 将展平后的数据按 AI Core 均分，每核再切成
 *            tileNum * BUFFER_NUM 个 tile；
 *          - 采用 TPipe + TQue 双缓冲流水：CopyIn -> Compute -> CopyOut；
 *          - Compute 阶段调用 AscendC::Add 完成逐元素半精度加法。
 *
 *        编译说明：本文件由 CANN 的 ascendc_library / bisheng 编译为设备侧代码，
 *        通过相对路径包含 Host 侧共用的 Tiling 头文件，无需额外 include 配置。
 */
#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

/* 双缓冲深度，必须与 op_host/add_custom_tiling.h 中的 ADD_CUSTOM_BUFFER_NUM 一致。 */
constexpr int32_t BUFFER_NUM = static_cast<int32_t>(ADD_CUSTOM_BUFFER_NUM);

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                const AddCustomTilingData &tiling)
    {
        blockLength_ = tiling.blockLength;
        tileLength_ = tiling.tileLength;
        loopCount_ = static_cast<int32_t>(tiling.tileNum) * BUFFER_NUM;

        /* 每个 AI Core 按 blockIdx 取自己负责的连续数据段。 */
        uint32_t coreOffset = blockLength_ * AscendC::GetBlockIdx();
        xGm.SetGlobalBuffer((__gm__ half *)x + coreOffset, blockLength_);
        yGm.SetGlobalBuffer((__gm__ half *)y + coreOffset, blockLength_);
        zGm.SetGlobalBuffer((__gm__ half *)z + coreOffset, blockLength_);

        /* 为三条队列各申请 BUFFER_NUM 个 tile 大小的 UB buffer。 */
        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < loopCount_; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        uint32_t tileOffset = static_cast<uint32_t>(progress) * tileLength_;
        /* GM -> UB，tileLength_ 为 16 的倍数，满足 32 字节对齐要求。 */
        AscendC::DataCopy(xLocal, xGm[tileOffset], tileLength_);
        AscendC::DataCopy(yLocal, yGm[tileOffset], tileLength_);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        (void)progress;
        AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        AscendC::LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        /* z = x + y（float16 逐元素加法） */
        AscendC::Add(zLocal, xLocal, yLocal, tileLength_);
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        uint32_t tileOffset = static_cast<uint32_t>(progress) * tileLength_;
        /* UB -> GM */
        AscendC::DataCopy(zGm[tileOffset], zLocal, tileLength_);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> yGm;
    AscendC::GlobalTensor<half> zGm;
    uint32_t blockLength_ = 0;
    uint32_t tileLength_ = 0;
    int32_t loopCount_ = 0;
};

/**
 * @brief 核函数入口。Tiling 参数按值传入，避免额外 GM tiling 缓冲。
 * @param x       输入张量 x 的 GM 地址（float16）
 * @param y       输入张量 y 的 GM 地址（float16）
 * @param z       输出张量 z 的 GM 地址（float16）
 * @param tiling  Host 侧计算好的切分参数
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 AddCustomTilingData tiling)
{
    KernelAdd op;
    op.Init(x, y, z, tiling);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
/**
 * @brief Host 侧调用封装：使用 <<<>>> 内核调用符把核函数下发到指定 Stream。
 *        该函数与核函数一起编译进 Kernel 动态库，由 op_host/add_custom.cpp 声明并调用。
 */
void add_custom_do(uint32_t blockDim, void *stream, uint8_t *x, uint8_t *y, uint8_t *z,
                   AddCustomTilingData tiling)
{
    add_custom<<<blockDim, nullptr, stream>>>(x, y, z, tiling);
}
#endif
