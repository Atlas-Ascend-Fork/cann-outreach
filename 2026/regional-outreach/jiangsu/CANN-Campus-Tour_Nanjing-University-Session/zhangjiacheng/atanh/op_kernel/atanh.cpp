/**
 * atanh.cpp —— atanh 算子 Kernel 侧实现（Ascend C）
 *
 * 功能：对输入张量逐元素计算反双曲正切函数 atanh(x)
 *   atanh(x) = 0.5 * ln((1 + x) / (1 - x)),  x in (-1, 1)
 *   x = -1   -> -inf
 *   x = 1    -> +inf
 *   |x| > 1  -> NaN
 *
 * 输入：x，float16，4 维 ND 格式 [N4, N3, N2, N1]
 * 输出：y，float16，与输入同 Shape
 *
 * 实现要点：
 *   - half 输入先转 float 计算（提升精度），再转回 half 输出
 *   - 按 256B 对齐块（128 元素/块）搬运，使用 LocalTensor 做中间计算
 *   - 标量计算使用 Ascend C 提供的数学接口（Adds / Sub / Div / Log / Mul）
 */
#include "kernel_operator.h"
#include "lib/matmul/matmul.h"
#include "lib/tiling/tiling.h"

#include "../op_host/atanh_tiling.h"

using namespace Ascend::C;

namespace atanh {

class AtanhKernel {
public:
    __aicore__ inline AtanhKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AtanhTiling &tiling)
    {
        total_ = tiling.total;
        blockCount_ = tiling.blockCount;
        calcCount_ = tiling.calcCount;

        xGm_.SetGlobalBuffer((__gm __half *)x);
        yGm_.SetGlobalBuffer((__gm __half *)y);

        // 输入/输出各一条队列，double buffer 提升搬运效率
        pipeIN_.InitBuffer(Q_, 2, ATANH_BLOCK_CAPACITY * sizeof(half));
        pipeOUT_.InitBuffer(Q_, 2, ATANH_BLOCK_CAPACITY * sizeof(half));

        // float 中间计算缓冲区（half -> float 提升精度）
        inFloatBuf_.InitBuffer(Q_, 1, ATANH_BLOCK_CAPACITY * sizeof(float));
        outFloatBuf_.InitBuffer(Q_, 1, ATANH_BLOCK_CAPACITY * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        uint32_t remain = total_;
        for (uint32_t blockIdx = 0; blockIdx < blockCount_; ++blockIdx) {
            uint32_t count = Min(remain, calcCount_);

            // 1. 从 GM 搬运 half 输入到 UB
            CopyIn(count);
            // 2. half -> float，计算 atanh，float -> half
            Compute(count);
            // 3. 从 UB 搬运 half 输出到 GM
            CopyOut(count);

            remain -= count;
            if (remain == 0) {
                break;
            }
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t count)
    {
        pipeIN_.AllocTensor(inHalf_);
        DataCopy(inHalf_, xGm_, count * sizeof(half));
        pipeIN_.EnQue(inHalf_);
        inHalf_ = pipeIN_.DeQue<half>();
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        // half -> float（提升精度）
        pipeF_.AllocTensor(inFloat_);
        DataCopy(inFloat_, inHalf_, count * sizeof(half));
        pipeF_.EnQue(inFloat_);
        inFloat_ = pipeF_.DeQue<float>();

        // atanh(x) = 0.5 * ln((1 + x) / (1 - x))
        // 使用 float 域数学接口逐元素计算
        ComputeAtanhFloat(outFloat_, inFloat_, count);

        // float -> half 写回输出队列
        pipeOUT_.AllocTensor(outHalf_);
        DataCopy(outHalf_, outFloat_, count * sizeof(float));
        pipeOUT_.EnQue(outHalf_);
        outHalf_ = pipeOUT_.DeQue<half>();
    }

    __aicore__ inline void CopyOut(uint32_t count)
    {
        DataCopy(yGm_, outHalf_, count * sizeof(half));
        pipeOUT_.FreeTensor(outHalf_);
    }

    // atanh 数学计算：输入/输出均为 float（LocalTensor）
    // atanh(x) = 0.5 * ln((1 + x) / (1 - x))
    __aicore__ inline void ComputeAtanhFloat(LocalTensor<float> &dst,
                                              const LocalTensor<float> &src,
                                              uint32_t count)
    {
        // 1 + x
        LocalTensor<float> onePlus = dst;
        Adds(onePlus, src, 1.0f, count);

        // x - 1（取负得 1 - x）
        LocalTensor<float> oneMinus = dst;
        Sub(oneMinus, src, 1.0f, count); // oneMinus = x - 1

        // -(1 + x) / (x - 1) = (1 + x) / (1 - x)
        LocalTensor<float> ratio = dst;
        Mul(ratio, onePlus, -1.0f, count);   // -(1 + x)
        Div(ratio, ratio, oneMinus, count);  // (1 + x) / (1 - x)

        // 0.5 * ln(ratio)
        Log(ratio, count);                   // ln((1+x)/(1-x))
        Mul(ratio, ratio, 0.5f, count);     // 0.5 * ln(...)
        Copy(dst, ratio, count);
    }

private:
    uint32_t total_;
    uint32_t blockCount_;
    uint32_t calcCount_;

    TPipeBuf<BufType::VEC> pipeIN_;
    TPipeBuf<BufType::VEC> pipeOUT_;
    TPipeBuf<BufType::VEC> pipeF_;
    TPQUT Q_;
    GlobalTensor xGm_;
    GlobalTensor yGm_;

    LocalTensor<half> inHalf_;
    LocalTensor<half> outHalf_;
    LocalTensor<float> inFloat_;
    LocalTensor<float> outFloat_;
};

} // namespace atanh

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    ASCENDC_IO_BUFFER_ACCESSOR_INIT(GetTilingData, atanh::AtanhTiling, tiling);
    atanh::AtanhKernel op;
    op.Init(x, y, tiling);
    op.Process();
}
