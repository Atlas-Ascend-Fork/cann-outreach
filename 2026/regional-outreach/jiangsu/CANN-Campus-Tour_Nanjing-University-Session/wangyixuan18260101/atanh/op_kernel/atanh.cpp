/**
 * @file    atanh.cpp
 * @brief   Atanh 算子 Kernel 侧实现（Ascend C）
 *
 * 数学表达式： y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
 *   - 输入 x、输出 y 均为 4 维张量，shape 形如 [N4, N3, N2, N1]
 *   - 数据类型：float16（half）；数据格式：ND
 *   - ND 格式下张量在 HBM 中连续排布，故 4 维 shape 可安全展平为 1 维按元素计算
 *
 * 精度策略：
 *   float16 的表示上限为 65504，当 x 接近 ±1 时 (1 + x) / (1 - x) 会迅速超出该范围
 *   （例如 x = 0.9999 时比值约 2e4，x = 0.99999 时溢出为 inf），直接在半精度域内
 *   做除法与取对数会丢失有效信息。因此核内统一执行：
 *       Cast(float16 -> float32) -> float32 域内完成除法与自然对数 -> Cast(float32 -> float16)
 *
 * 特殊值（与 IEEE 754 / numpy.arctanh 语义保持一致）：
 *   x = ±1     -> y = ±inf   （1 - x = 0，除法得 ±inf，ln(inf) = inf，再乘 0.5 仍为 inf）
 *   |x| > 1    -> y = NaN    （1 - x < 0，比值取负，ln(负数) 得 NaN）
 *   x = 0      -> y = 0
 *   x = NaN    -> y = NaN
 *
 * 流水结构（经典三级流水，输入/输出队列各 2 buffer 做 ping-pong）：
 *   CopyIn  —— 将 x 的一个 tile 从 HBM（Global Memory）搬到 UB（Local Memory）
 *   Compute —— 在 UB 内完成 Cast / Adds / Muls / Div / Ln / Muls / Cast
 *   CopyOut —— 将 y 的该 tile 从 UB 搬回 HBM
 */
#include "kernel_operator.h"

/**
 * 本算子仅支持 float16。标准 Ascend C 构建流程会依据算子原型中的 dtype 通过编译
 * 选项注入 DTYPE_X / DTYPE_Y，此处保留兜底定义，便于直接用 ccec_compiler 独立编译。
 */
#ifndef DTYPE_X
#define DTYPE_X half
#endif
#ifndef DTYPE_Y
#define DTYPE_Y half
#endif

using namespace AscendC;

namespace {
constexpr int32_t BUFFER_NUM = 2;      // 每个 Queue 的 Buffer 数量（ping-pong 双缓冲）
constexpr float SCALAR_ONE = 1.0f;     // 常数 1
constexpr float SCALAR_NEG_ONE = -1.0f;// 常数 -1
constexpr float SCALAR_HALF = 0.5f;    // 系数 1/2
}  // namespace

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    /**
     * @brief 初始化：计算当前核负责的数据范围，并完成 Queue / TBuf 内存分配
     * @param x           输入 x 在 HBM 上的首地址
     * @param y           输出 y 在 HBM 上的首地址
     * @param totalLength 全部元素个数（4 维 shape 的乘积）
     * @param blockLength 每核负责的元素个数（Host 侧按 32B 对齐计算）
     * @param tileLength  每核单次搬运/计算的元素个数（Host 侧按 UB 容量计算）
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t blockLength,
                                uint32_t tileLength)
    {
        // tileLength 为 0 时退化处理，避免 InitBuffer 申请 0 字节
        this->tileLength = (tileLength == 0U) ? 1U : tileLength;

        // 当前核在整体数据中的起始偏移
        const uint32_t startOffset = blockLength * static_cast<uint32_t>(GetBlockIdx());
        if (startOffset < totalLength) {
            const uint32_t remain = totalLength - startOffset;
            this->coreLength = (remain < blockLength) ? remain : blockLength;
        } else {
            this->coreLength = 0;  // 数据量不足，该核无任务
        }

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_X *>(x) + startOffset, this->coreLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_Y *>(y) + startOffset, this->coreLength);

        // 输入、输出队列：float16，各 2 个 buffer
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Y));

        // float32 中间量：x 的 fp32 副本、1 + x、1 - x、比值（后续复用为 ln 结果）
        pipe.InitBuffer(fp32XBuf, static_cast<int32_t>(this->tileLength) * static_cast<int32_t>(sizeof(float)));
        pipe.InitBuffer(fp32NumBuf, static_cast<int32_t>(this->tileLength) * static_cast<int32_t>(sizeof(float)));
        pipe.InitBuffer(fp32DenBuf, static_cast<int32_t>(this->tileLength) * static_cast<int32_t>(sizeof(float)));
        pipe.InitBuffer(fp32RatioBuf, static_cast<int32_t>(this->tileLength) * static_cast<int32_t>(sizeof(float)));
    }

    /**
     * @brief 主流程：按 tileLength 分块，逐块执行 CopyIn -> Compute -> CopyOut
     */
    __aicore__ inline void Process()
    {
        if (this->coreLength == 0U) {
            return;
        }
        const uint32_t loopCount = (this->coreLength + this->tileLength - 1U) / this->tileLength;
        for (uint32_t i = 0; i < loopCount; ++i) {
            const uint32_t offset = i * this->tileLength;
            const uint32_t remain = this->coreLength - offset;
            const uint32_t curLength = (remain < this->tileLength) ? remain : this->tileLength;
            CopyIn(offset, curLength);
            Compute(curLength);
            CopyOut(offset, curLength);
        }
    }

private:
    /**
     * @brief 搬入：HBM -> UB
     * @note  使用 DataCopyPad 支持非 32B 对齐的尾块长度（shape 末维可能不是 8 的倍数）
     */
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t curLength)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();

        DataCopyExtParams copyParams{1, curLength * static_cast<uint32_t>(sizeof(DTYPE_X)), 0, 0, 0};
        DataCopyPadExtParams<DTYPE_X> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, xGm[offset], copyParams, padParams);

        inQueueX.EnQue(xLocal);
    }

    /**
     * @brief 计算：y = 0.5 * ln((1 + x) / (1 - x))，在 float32 域内完成
     */
    __aicore__ inline void Compute(uint32_t curLength)
    {
        const int32_t count = static_cast<int32_t>(curLength);

        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = outQueueY.AllocTensor<DTYPE_Y>();

        LocalTensor<float> xFp32 = fp32XBuf.Get<float>();
        LocalTensor<float> numBuf = fp32NumBuf.Get<float>();
        LocalTensor<float> denBuf = fp32DenBuf.Get<float>();
        LocalTensor<float> ratioBuf = fp32RatioBuf.Get<float>();

        // 1) float16 -> float32（无损提升，避免中间量溢出）
        Cast(xFp32, xLocal, RoundMode::CAST_NONE, count);
        // 2) num = 1 + x
        Adds(numBuf, xFp32, SCALAR_ONE, count);
        // 3) den = 1 - x = (-x) + 1
        Muls(denBuf, xFp32, SCALAR_NEG_ONE, count);
        Adds(denBuf, denBuf, SCALAR_ONE, count);
        // 4) ratio = (1 + x) / (1 - x)
        //    den 为 0 时得 ±inf，den 为负时比值取负（后续 Ln 得 NaN），与 IEEE 语义一致
        Div(ratioBuf, numBuf, denBuf, count);
        // 5) num 复用为对数结果：num = ln(ratio)
        Ln(numBuf, ratioBuf, count);
        // 6) y = 0.5 * ln(ratio)
        Muls(numBuf, numBuf, SCALAR_HALF, count);
        // 7) float32 -> float16（就近舍入）
        Cast(yLocal, numBuf, RoundMode::CAST_RINT, count);

        outQueueY.EnQue<DTYPE_Y>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    /**
     * @brief 搬出：UB -> HBM
     */
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t curLength)
    {
        LocalTensor<DTYPE_Y> yLocal = outQueueY.DeQue<DTYPE_Y>();

        DataCopyExtParams copyParams{1, curLength * static_cast<uint32_t>(sizeof(DTYPE_Y)), 0, 0, 0};
        DataCopyPad(yGm[offset], yLocal, copyParams);

        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<TPosition::VECCALC> fp32XBuf;
    TBuf<TPosition::VECCALC> fp32NumBuf;
    TBuf<TPosition::VECCALC> fp32DenBuf;
    TBuf<TPosition::VECCALC> fp32RatioBuf;

    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;

    uint32_t coreLength = 0;  // 当前核实际负责的元素个数
    uint32_t tileLength = 0;  // 单次处理的元素个数
};

/**
 * @brief 核函数入口
 * @note  参数顺序固定为：输入、输出、workspace、tiling；函数名与算子原型 Atanh 的
 *        蛇形命名保持一致，供算子框架按 OpType 映射到本核函数
 */
extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;  // 逐元素计算无需额外 workspace
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength, tilingData.blockLength, tilingData.tileLength);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}
