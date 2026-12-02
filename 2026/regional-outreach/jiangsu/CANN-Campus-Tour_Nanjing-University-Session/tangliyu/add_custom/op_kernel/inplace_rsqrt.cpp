/**
 * @file inplace_rsqrt.cpp
 * @brief InplaceRsqrt 算子 Kernel 侧实现（AscendC）
 *
 * 功能：对 4 维形状 [N4, N3, N2, N1]、float16、ND 格式的输入张量
 *       原位计算 y = 1/sqrt(x)，结果直接写回 self 所在的全局内存。
 *
 * 实现：多核分块 + 双缓冲流水；向量化计算使用 AscendC::Rsqrt
 *       高阶向量接口（底层生成 vrsqrt 向量指令），全流程无标量循环。
 */
#include "kernel_operator.h"
#include "inplace_rsqrt_tiling.h"

using namespace AscendC;

namespace {
constexpr int32_t BUFFER_NUM = 2; // 双缓冲流水深度
} // namespace

class KernelInplaceRsqrt {
public:
    __aicore__ inline KernelInplaceRsqrt() {}

    /**
     * @brief 初始化
     * @param self         输入/输出全局内存地址（原位）
     * @param totalLength  张量元素总数
     * @param blockLength  本核处理的元素数（按 idx 偏移分配，可能越界裁剪）
     * @param tileLength   每次循环处理的元素数
     */
    __aicore__ inline void Init(GM_ADDR self, uint32_t totalLength, uint32_t blockLength, uint32_t tileLength)
    {
        this->totalLength = totalLength;
        this->blockLength = blockLength;
        this->tileLength = tileLength;

        // 原位读写：输入输出为同一块全局内存
        uint32_t blockIdx = GetBlockIdx();
        uint32_t start = blockIdx * blockLength;
        if (start >= totalLength) {
            this->blockLength = 0U; // 本核无数据
        } else {
            this->blockLength = (blockLength < totalLength - start) ? blockLength : (totalLength - start);
            selfGm.SetGlobalBuffer((__gm__ half*)self + start, this->blockLength);
        }
        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (this->blockLength == 0U) {
            return;
        }
        uint32_t loopCount = this->blockLength / this->tileLength; // 整 tile 数
        uint32_t tail = this->blockLength - loopCount * this->tileLength;

        // 整 tile 主循环：批量向量化
        for (uint32_t i = 0; i < loopCount; ++i) {
            CopyIn(i, this->tileLength, this->tileLength);
            Compute(this->tileLength);
            CopyOut(i, this->tileLength, this->tileLength);
        }
        // 余数尾部单独处理一次（仍为向量化，无标量循环）
        if (tail > 0U) {
            CopyIn(loopCount, tail, this->tileLength);
            Compute(tail);
            CopyOut(loopCount, tail, this->tileLength);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t progress, uint32_t dataLen, uint32_t bufCap)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        // 从 self 全局内存读入 UB（原位算子的输入源）
        DataCopy(xLocal, selfGm[progress * this->tileLength], dataLen * sizeof(half));
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t dataLen)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        // 1/sqrt(x)：向量化高阶接口，底层映射到 vrsqrt 向量指令
        AscendC::Rsqrt(yLocal, xLocal, dataLen);
        inQueueX.FreeTensor(xLocal);
        outQueueY.EnQue(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t progress, uint32_t dataLen, uint32_t bufCap)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        // 原位写回 self 同一块全局内存
        DataCopy(selfGm[progress * this->tileLength], yLocal, dataLen * sizeof(half));
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> selfGm;

    uint32_t totalLength = 0U;
    uint32_t blockLength = 0U;
    uint32_t tileLength = 0U;
};

/**
 * @brief Kernel 入口
 * @param self      输入/输出（原位覆盖）float16 数据，形状 [N4,N3,N2,N1]
 * @param tiling    tiling 数据
 * @param workspace 预留工作空间
 */
extern "C" __global__ __aicore__ void inplace_rsqrt(GM_ADDR self, GM_ADDR tiling, GM_ADDR workspace)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelInplaceRsqrt op;
    op.Init(self, tilingData.totalLength, tilingData.blockLength, tilingData.tileLength);
    op.Process();
}
