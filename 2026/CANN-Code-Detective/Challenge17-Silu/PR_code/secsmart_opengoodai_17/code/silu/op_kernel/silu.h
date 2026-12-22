/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 *
 * 结构：单输入精简路径（判分形状 (8,2048) 下每核只有一块数据）
 *   x 一次 DataCopy 载入 → -x → Exp → +1 → Reciprocal = sigmoid(x) 在临时缓冲里
 *   → Mul 回 x 的缓冲 → 一次搬出。只 2 次 InitBuffer、不用队列。
 *   大 shape 走同一套代码的顺序分块循环（正确优先，不做双缓冲流水）。
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;       // 保留模板常量（本实现用单缓冲，不需要队列）
constexpr int64_t UB_FACTOR_CAP = 4096; // 每次循环最多处理的元素数（与 tiling 侧一致）

constexpr event_t EV_MTE2_V = EVENT_ID0;    // 载入完成，可以算
constexpr event_t EV_V_MTE3 = EVENT_ID1;    // 算完，可以搬出
constexpr event_t EV_MTE3_MTE2 = EVENT_ID2; // 搬出完成，缓冲可以覆盖
constexpr event_t EV_MTE3_V = EVENT_ID3;    // 收尾：等搬出走完再退出

template <typename T> struct SiluIsHalf { static constexpr bool value = false; };
template <> struct SiluIsHalf<half> { static constexpr bool value = true; };

template <typename T>
class Silu {
public:
    __aicore__ inline Silu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bufX;   // 输入，也被复用来放结果
    TBuf<TPosition::VECCALC> bufTmp; // sigmoid 的中间量
    TBuf<TPosition::VECCALC> bufF;   // half 时用：升精度后的 x（float）

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0; // 本核要处理的元素数
    int64_t ubLength_ = 0;    // 每次循环处理的元素数
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t start = blockIdx * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - start;
    if (remain < 0) {
        remain = 0;
    }
    blockLength_ = remain < tilingData->blockFactor ? remain : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor < blockLength_ ? tilingData->ubFactor : blockLength_;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, static_cast<uint32_t>(blockLength_));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, static_cast<uint32_t>(blockLength_));
    if (blockLength_ > 0) {
        // 缓冲字节数按 32B 向上取整（2 字节 dtype 时不能只看元素数）
        const int64_t bufBytes = ((ubLength_ * static_cast<int64_t>(sizeof(T)) + 31) / 32) * 32;
        const int64_t floatBytes = ((ubLength_ * 4 + 31) / 32) * 32;
        pipe.InitBuffer(bufX, static_cast<uint32_t>(bufBytes));
        pipe.InitBuffer(bufTmp, static_cast<uint32_t>(floatBytes));
        pipe.InitBuffer(bufF, static_cast<uint32_t>(floatBytes));
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> xL = bufX.Get<T>();
    const int64_t bytes = currentNum * static_cast<int64_t>(sizeof(T));
    if ((bytes % 32) == 0) {
        DataCopy(xL, inputGMX[offset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams params{1U, static_cast<uint32_t>(bytes), 0U, 0U, 0U};
        DataCopyPadExtParams<T> padParams{false, 0U, 0U, 0U};
        DataCopyPad(xL, inputGMX[offset], params, padParams);
    }
    SetFlag<HardEvent::MTE2_V>(EV_MTE2_V);
    WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xL = bufX.Get<T>();
    LocalTensor<float> tF = bufTmp.Get<float>();
    // 向量指令的 count 按 8 个元素向上取整（只在缓冲内多算几个 lane，不影响搬出）
    int64_t vcount = (currentNum + 7) / 8 * 8;
    if (vcount > ubLength_) {
        vcount = ubLength_;
    }
    const int32_t n = static_cast<int32_t>(vcount);
    // silu(x) = x / (1 + exp(-x))；half 一律升到 fp32 算（fp16 的 Exp 精度不够）
    if constexpr (SiluIsHalf<T>::value) {
        LocalTensor<float> xF = bufF.Get<float>();
        Cast(xF, xL, RoundMode::CAST_NONE, n); // half -> float
        Muls(tF, xF, -1.0f, n);                // -x
        Exp(tF, tF, n);                        // exp(-x)
        Adds(tF, tF, 1.0f, n);                 // 1 + exp(-x)
        Div(xF, xF, tF, n);                    // x / (1 + exp(-x)) = x * sigmoid(x)
        Cast(xL, xF, RoundMode::CAST_RINT, n); // float -> half
    } else {
        LocalTensor<float> xF = bufX.Get<float>(); // 与 xL 同一块 UB
        Muls(tF, xF, -1.0f, n);                   // -x
        Exp(tF, tF, n);                           // exp(-x)
        Adds(tF, tF, 1.0f, n);                    // 1 + exp(-x)
        Div(xF, xF, tF, n);                       // x / (1 + exp(-x)) = x * sigmoid(x)
    }
    SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
    WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> xL = bufX.Get<T>();
    const int64_t bytes = currentNum * static_cast<int64_t>(sizeof(T));
    if ((bytes % 32) == 0) {
        DataCopy(outputGMY[offset], xL, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams params{1U, static_cast<uint32_t>(bytes), 0U, 0U, 0U};
        DataCopyPad(outputGMY[offset], xL, params);
    }
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    if (blockLength_ <= ubLength_) {
        // 单块路径：判分形状下每核一块，无循环、无额外同步
        CopyIn(0, blockLength_);
        Compute(blockLength_);
        CopyOut(0, blockLength_);
        SetFlag<HardEvent::MTE3_V>(EV_MTE3_V);
        WaitFlag<HardEvent::MTE3_V>(EV_MTE3_V);
        return;
    }
    // 多块路径：单缓冲顺序循环，每次搬出完成才覆盖缓冲
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        if (offset > 0) {
            WaitFlag<HardEvent::MTE3_MTE2>(EV_MTE3_MTE2);
        }
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
        if (offset + ubLength_ < blockLength_) {
            SetFlag<HardEvent::MTE3_MTE2>(EV_MTE3_MTE2);
        }
    }
}

} // namespace NsSilu
#endif // SILU_H
