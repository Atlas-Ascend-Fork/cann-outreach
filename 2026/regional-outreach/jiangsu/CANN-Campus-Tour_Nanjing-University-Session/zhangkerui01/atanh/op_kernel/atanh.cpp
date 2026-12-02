/*
 * atanh 算子 Kernel 侧实现（Ascend C，AI Core Vector 编程范式）
 *
 * 功能：对 4 维 float16 张量逐元素计算反双曲正切
 *       y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
 *
 * 实现说明：
 *   1. 输入/输出为 float16，中间计算提升到 float32 以保证精度；
 *   2. 数据按 Tiling 拆分为多核（block）与核内多循环（tile），
 *      采用 double buffer（MTE2 -> Vector -> MTE3）流水；
 *   3. 计算 atanh(x) = 0.5 * ln((1 + x) / (1 - x))。
 */
#include "kernel_operator.h"
#include "atanh_tiling.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;  // double buffer 深度
constexpr uint32_t ALIGN_NUM = 16;  // fp16 向量指令按 16 元素对齐

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength,
                                uint32_t blockLength, uint32_t tileNum, uint32_t tileLength)
    {
        this->tileNum = tileNum;
        this->tileLength = tileLength;

        // 计算本核的有效处理长度（末端核可能不足 blockLength）
        uint32_t blockIdx = GetBlockIdx();
        uint32_t start = blockIdx * blockLength;
        this->validLength = (start >= totalLength) ? 0 :
            ((totalLength - start < blockLength) ? (totalLength - start) : blockLength);

        xGm.SetGlobalBuffer((__gm__ half *)x + start, blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + start, blockLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
        // float32 中间临时缓冲：num = 1 + x，den = 1 - x，复用保存 ln 结果
        pipe.InitBuffer(tmpBufNum, tileLength * sizeof(float));
        pipe.InitBuffer(tmpBufDen, tileLength * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (validLength == 0) {
            return;
        }
        for (uint32_t i = 0; i < tileNum; ++i) {
            uint32_t offset = i * tileLength;
            uint32_t len = (i == tileNum - 1) ? (validLength - offset) : tileLength;
            CopyIn(offset, len);
            Compute(len);
            CopyOut(offset, len);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        // 搬运长度按 16 对齐，避免非对齐 DataCopy 问题；对齐填充部分参与计算但不影响有效结果
        DataCopy(xLocal, xGm[offset], RoundUp(len, ALIGN_NUM));
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        LocalTensor<float> num = tmpBufNum.Get<float>();
        LocalTensor<float> den = tmpBufDen.Get<float>();
        uint32_t computeLen = RoundUp(len, ALIGN_NUM);

        // 提升到 float32 计算：num = 1 + x，den = 1 - x
        Cast(num, xLocal, RoundMode::CAST_NONE, computeLen);
        Cast(den, xLocal, RoundMode::CAST_NONE, computeLen);
        Adds(num, num, 1.0f, computeLen);
        Subs(den, den, 1.0f, computeLen);

        // num = (1 + x) / (1 - x)
        Div(num, num, den, computeLen);
        // num = ln((1 + x) / (1 - x))
        Ln(num, num, computeLen);
        // num = 0.5 * ln((1 + x) / (1 - x))
        Muls(num, num, 0.5f, computeLen);

        // 结果写回 float16
        Cast(yLocal, num, RoundMode::CAST_RINT, computeLen);

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm[offset], yLocal, RoundUp(len, ALIGN_NUM));
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<TPosition::VECCALC> tmpBufNum;
    TBuf<TPosition::VECCALC> tmpBufDen;

    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint32_t validLength = 0; // 本核需要处理的元素个数
    uint32_t tileNum = 0;     // 核内循环次数
    uint32_t tileLength = 0;  // 单次循环处理的元素个数
};

// 算子核函数入口：与 Host 侧注册的算子类型 atanh 对应
extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AtanhTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength, tilingData.blockLength,
            tilingData.tileNum, tilingData.tileLength);
    op.Process();
}
