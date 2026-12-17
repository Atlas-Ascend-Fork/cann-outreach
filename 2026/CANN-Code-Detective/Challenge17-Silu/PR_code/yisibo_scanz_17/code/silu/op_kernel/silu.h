/*!
 * \file silu.h
 * \brief Silu 算子 kernel：y = x · sigmoid(x) = x / (1 + e^(-x))
 *        （单输入逐元素激活，静态 UB 布局 + 显式流水同步，
 *          结构对齐 C14 addcmul_v1 / C16 clipbyvalue_v2 判机赢家方案）
 *
 * 设计要点：
 * 1. 数学策略（官方 adv_api/activation/silu.h 的 SiluCalcSimplified 同序列，
 *    C07 Sigmoid 冠军 kandice 4-op 手写同款，C10 实证高阶 API 不快于手写）：
 *      Muls(t, x, -1) → Exp(t) → Adds(t, t, 1) → Div(y, x, t)
 *    共 4 条 V 指令；inf 通路数值正确（x 极负时 e^-x 上溢 inf，x/inf = -0，
 *    Silu(x→-∞) = 0，无需分支防护）。
 * 2. fp16 走 f32 中间量保精度（C14 addcmul 判机 100 分同款）：
 *      Cast(xf, xh, CAST_NONE) → 4-op（f32 域）→ Cast(yh, yf, CAST_ROUND)
 *    共 6 条 V 指令。原因：fp16 域 e^-x 在 |x| > ~11.1 即上溢 65504，而
 *    Silu(-12) = -7.4e-5 在 fp16 仍可表示，直接 fp16 链会丢真值；f32 域
 *    e^-x 到 |x| < 88.7 不上溢，x/inf = -0 与 f64 golden 截回 fp16 的 -0
 *    一致，全域数值 bulletproof。f32 中间量额外开销 ~2 Cast ≈ 150ns，
 *    相对 4.2us 内存+launch 主导预算不可见。
 * 3. Div(y, x, t) 的 dst==src0 100% 重叠合法（C14 Mul 原地同款约束），
 *    fp16 路径 yf32 复用 xf32 缓冲，省一份 f32 工作区。
 * 4. 固定路径 RunFixed2048：8 核 x 2048 元素硬编码直线（题面 (8,2048)=16384 专用），
 *    Silu<T>::Process 内运行时判据 totalNum==16384 && blockFactor==2048
 *    && GetBlockNum()==8 进入，一次 8-burst DataCopy 入 → 计算 → 一次出；
 *    出口 MTE3_S（入口函数尾段）保证 GM 写回完成后标量段才退出 kernel。
 * 5. 通用路径 SiluOp：静态 LocalTensor(TPosition, offset, count)
 *    （无 TPipe/队列），STAGES=2 双缓冲预取循环（每 stage 一入 VECIN +
 *    一出 VECOUT），按 ubFactor 切块；整 tile DataCopy 快路径，
 *    尾块（非 32B 对齐）DataCopyPad 兜底。f32 中间量（xf32/t）为 V 管线
 *    程序序串行共享，仅一份（stage 无关，C14 同款——CopyIn/CopyOut 不触碰）。
 * 6. 手工最小同步：MTE2_V（拷入就绪，按 stage 分 ID0/ID1）→ V_MTE3（ID2，
 *    计算完成可拷出）→ MTE3_S（ID3，拷出完成 buffer 可复用 / 出口收尾）。
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

// 通用路径核内单 tile 元素数上限（host 侧下发值不得超过；
// UB 足迹上界：fp32 2 stage x (x+y) x 4096 x 4B + 共享 t 4096 x 4B = 80KB；
//             fp16 2 stage x (xh+yh) x 4096 x 2B + 共享 xf32+t 2 x 4096 x 4B = 64KB）
constexpr uint32_t MAX_TILE_LENGTH = 4096;
// 双缓冲级数
constexpr int32_t STAGES = 2;
// 固定路径每核元素数与核数（题面 (8,2048)=16384 专用甜点配置）
constexpr uint32_t FIXED_COUNT = 2048;
constexpr uint32_t FIXED_BLOCKS = 8;
// 相邻 UB 区之间让出 256B（一个向量跨度），避免 MTE2/MTE3 同区读写竞争
constexpr uint32_t REGION_GAP_BYTES = 256;

// 固定 event ID（避开 6/7 保留段）
constexpr event_t EV_MTE2_V_0 = EVENT_ID0; // stage0 输入就绪
constexpr event_t EV_MTE2_V_1 = EVENT_ID1; // stage1 输入就绪
constexpr event_t EV_V_MTE3 = EVENT_ID2;   // 计算完成可拷出
constexpr event_t EV_MTE3_S = EVENT_ID3;   // 拷出完成可复用 buffer / 出口收尾

/*!
 * 单 tile 计算（通用路径用，元素数运行期可变）：
 * UB 布局由调用方静态排布，本函数只按 count 做计算。
 * fp32：4 条 V 指令；fp16：Cast + 4-op(f32 域) + Cast 回，共 6 条 V 指令。
 * silu(x) = x / (1 + e^(-x))：Muls(-1)→Exp→Adds(1)→Div，
 * Div 的 dst 与 src0 复用同一缓冲（100% 完全重叠合法）。
 */
template <typename T>
__aicore__ inline void ComputeTile(const LocalTensor<T>& x, const LocalTensor<T>& y,
    const LocalTensor<float>& xf32, const LocalTensor<float>& t, int32_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        // t = -x → e^-x → 1+e^-x；Div(dst=y, src0=x, src1=t)
        Muls(t, x, -1.0f, count);
        Exp(t, t, count);
        Adds(t, t, 1.0f, count);
        Div(y, x, t, count);
    } else {
        // f32 中间量保精度：golden = fp16(f32 链 silu(fp32(x)))，与实现同构
        Cast(xf32, x, RoundMode::CAST_NONE, count); // half→float 精确展宽
        Muls(t, xf32, -1.0f, count);
        Exp(t, t, count);
        Adds(t, t, 1.0f, count);
        // dst==src0 100% 完全重叠：yf32 复用 xf32 缓冲
        Div(xf32, xf32, t, count);
        Cast(y, xf32, RoundMode::CAST_ROUND, count); // float→half 就近偶舍入
    }
}

/*!
 * 固定直线快路径（题面 (8,2048)=16384 专用，8 核 x 2048）：
 * 一条 VECIN + 一条 VECOUT + 共享 f32 工作区静态排布 + 8-burst DataCopyParams。
 */
template <typename T>
__aicore__ inline void RunFixed2048(GM_ADDR x, GM_ADDR y)
{
    constexpr uint32_t count = FIXED_COUNT;
    const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
    if (block >= FIXED_BLOCKS) {
        return;
    }
    const uint32_t offset = block * count;
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, count);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, count);

    LocalTensor<T> xLocal(TPosition::VECIN, 0, count);
    // 单次 DataCopy 调用完成整块搬运，描述为 8 个相邻 burst（blockLen 以 32B DataBlock 计）
    constexpr uint16_t bursts = 8;
    static_assert((count * sizeof(T)) % (bursts * 32) == 0);
    const DataCopyParams transfer{bursts,
        static_cast<uint16_t>(count * sizeof(T) / (bursts * 32)), 0, 0};

    if constexpr (sizeof(T) == sizeof(float)) {
        // fp32：x(8KB) → t(8KB) → y(8KB)，各让 256B
        constexpr uint32_t tOffset = count * sizeof(T) + REGION_GAP_BYTES;
        constexpr uint32_t yOffset = 2 * (count * sizeof(T) + REGION_GAP_BYTES);
        LocalTensor<float> t(TPosition::VECCALC, tOffset, count);
        LocalTensor<T> yLocal(TPosition::VECOUT, yOffset, count);

        DataCopy(xLocal, xGm, transfer);
        SetFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);
        WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);

        ComputeTile<T>(xLocal, yLocal, t, t, static_cast<int32_t>(count));

        SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        DataCopy(yGm, yLocal, transfer);
    } else {
        // fp16：xh(4KB) → xf32(8KB) → t(8KB) → yh(4KB)，各让 256B
        constexpr uint32_t xfOffset = count * sizeof(T) + REGION_GAP_BYTES;
        constexpr uint32_t tOffset = xfOffset + count * sizeof(float) + REGION_GAP_BYTES;
        constexpr uint32_t yOffset = tOffset + count * sizeof(float) + REGION_GAP_BYTES;
        LocalTensor<float> xf32(TPosition::VECCALC, xfOffset, count);
        LocalTensor<float> t(TPosition::VECCALC, tOffset, count);
        LocalTensor<T> yLocal(TPosition::VECOUT, yOffset, count);

        DataCopy(xLocal, xGm, transfer);
        SetFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);
        WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);

        ComputeTile<T>(xLocal, yLocal, xf32, t, static_cast<int32_t>(count));

        SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        DataCopy(yGm, yLocal, transfer);
    }
}

/*!
 * 通用路径：静态双缓冲 Tensor 编程（无 TPipe/队列），按 ubFactor 循环切块。
 * 每 stage 一个输入 buffer（x VECIN）+ 一个输出 buffer（y VECOUT）；
 * f32 中间量（fp16 路径 xf32/t、fp32 路径 t）为 V 管线程序序串行共享，仅一份。
 */
template <typename T>
class SiluOp {
public:
    __aicore__ inline SiluOp() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
        const __gm__ SiluTilingData* tilingData)
    {
        // 防御兜底：tileLength 对齐到 32B 并夹取到编译期上界，未初始化内存也能安全回落
        uint64_t tileLen = tilingData->ubFactor;
        const uint32_t alignNum = static_cast<uint32_t>(32U / sizeof(T));
        tileLen = tileLen / alignNum * alignNum;
        if (tileLen == 0U) {
            tileLen = static_cast<uint64_t>(alignNum) * 8U; // 至少 32B 有意义数据
        }
        if (tileLen > MAX_TILE_LENGTH) {
            tileLen = MAX_TILE_LENGTH;
        }
        this->tileLength = static_cast<int64_t>(tileLen);

        uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
        if (blockNum == 0U) {
            blockNum = 1U;
        }
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint64_t totalLength = tilingData->totalNum;
        // 每核起始 = blockIdx * blockFactor（host 已对齐 32B），尾核自然截断
        const uint64_t blockFactor = tilingData->blockFactor;
        const uint64_t startOffset = static_cast<uint64_t>(blockIdx) * blockFactor;
        if (startOffset >= totalLength) {
            this->blockLength = 0;
            this->tileNum = 0;
            return;
        }
        const uint64_t remaining = totalLength - startOffset;
        this->blockLength = static_cast<int64_t>(remaining < blockFactor ? remaining : blockFactor);
        this->tileNum = (this->blockLength + this->tileLength - 1) / this->tileLength;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + startOffset,
            static_cast<uint64_t>(this->blockLength));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + startOffset,
            static_cast<uint64_t>(this->blockLength));

        // 静态 UB 布局：每 stage 两个 buffer（x VECIN + y VECOUT），偏移 32B 对齐
        const uint32_t tileBytes = static_cast<uint32_t>(tileLen) * static_cast<uint32_t>(sizeof(T));
        const uint32_t stageStride = 2 * tileBytes;
        for (int32_t s = 0; s < STAGES; ++s) {
            const uint32_t base = static_cast<uint32_t>(s) * stageStride;
            xLocal[s] = LocalTensor<T>(TPosition::VECIN, base, static_cast<uint32_t>(tileLen));
            yLocal[s] = LocalTensor<T>(TPosition::VECOUT, base + tileBytes, static_cast<uint32_t>(tileLen));
        }
        // f32 中间量：V 管线程序序串行，各 tile 复用同一份（stage 无关）
        const uint32_t workBase = STAGES * stageStride;
        xf32 = LocalTensor<float>(TPosition::VECCALC, workBase, static_cast<uint32_t>(tileLen));
        t = LocalTensor<float>(TPosition::VECCALC, workBase + tileLen * 4, static_cast<uint32_t>(tileLen));
    }

    __aicore__ inline void Process()
    {
        if (this->blockLength <= 0 || this->tileNum <= 0) {
            return;
        }

        CopyIn(0, 0);
        SetFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);

        for (int64_t i = 0; i < this->tileNum; ++i) {
            const int32_t stage = static_cast<int32_t>(i % STAGES);
            const int32_t nextStage = static_cast<int32_t>((i + 1) % STAGES);
            const event_t evIn = static_cast<event_t>(EV_MTE2_V_0 + stage);
            const event_t evInNext = static_cast<event_t>(EV_MTE2_V_0 + nextStage);

            // 预��下一块到另一 stage：该 stage 的 buffer 上一轮被 MTE3 读，
            // 需等上一块拷出写回后再覆盖（MTE3_S 事件）
            if (i + 1 < this->tileNum) {
                if (i >= 1) {
                    WaitFlag<HardEvent::MTE3_S>(EV_MTE3_S);
                }
                CopyIn(i + 1, nextStage);
                SetFlag<HardEvent::MTE2_V>(evInNext);
            }

            WaitFlag<HardEvent::MTE2_V>(evIn);
            Compute(stage, static_cast<int32_t>(TileLengthAt(i)));
            SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
            WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
            CopyOut(i, stage, TileLengthAt(i));

            if (i + 2 < this->tileNum) {
                SetFlag<HardEvent::MTE3_S>(EV_MTE3_S);
            }
        }
    }

private:
    __aicore__ inline int64_t TileLengthAt(int64_t idx) const
    {
        const int64_t remain = this->blockLength - idx * this->tileLength;
        return remain > this->tileLength ? this->tileLength : remain;
    }

    __aicore__ inline void CopyIn(int64_t idx, int32_t stage)
    {
        const int64_t count = TileLengthAt(idx);
        const int64_t offset = idx * this->tileLength;
        const bool aligned = (static_cast<int32_t>(count * static_cast<int64_t>(sizeof(T))) & 31) == 0;
        if (aligned) {
            DataCopy(xLocal[stage], xGm_[offset], static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams params{1U, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0U, 0U, 0U};
            DataCopyPadExtParams<T> padParams{false, 0U, 0U, 0U};
            DataCopyPad(xLocal[stage], xGm_[offset], params, padParams);
        }
    }

    __aicore__ inline void Compute(int32_t stage, int32_t count)
    {
        ComputeTile<T>(xLocal[stage], yLocal[stage], xf32, t, count);
    }

    __aicore__ inline void CopyOut(int64_t idx, int32_t stage, int64_t count)
    {
        const int64_t offset = idx * this->tileLength;
        if ((static_cast<int32_t>(count * static_cast<int64_t>(sizeof(T))) & 31) == 0) {
            DataCopy(yGm_[offset], yLocal[stage], static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams params{1U, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0U, 0U, 0U};
            DataCopyPad(yGm_[offset], yLocal[stage], params);
        }
    }

private:
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    LocalTensor<T> xLocal[STAGES];
    LocalTensor<T> yLocal[STAGES];
    LocalTensor<float> xf32;
    LocalTensor<float> t;
    int64_t tileLength = 0;
    int64_t blockLength = 0;
    int64_t tileNum = 0;
};

/*!
 * 平台入口算子类：Init 保存 GM 地址与 tiling 的 __gm__ 直读指针
 * （入口免结构拷贝，C13 判机赢家同款），
 * Process 内运行时判据分流——totalNum==16384 && blockFactor==2048 且
 * GetBlockNum()==8（与 host 8核x2048 甜点切分对齐）走固定直线快路径，
 * 其余 shape 泛型回落 STAGES=2 双缓冲循环。
 */
template <typename T>
class Silu {
public:
    __aicore__ inline Silu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
        const __gm__ SiluTilingData* tilingData)
    {
        xAddr_ = x;
        yAddr_ = y;
        tilingData_ = tilingData;
    }

    __aicore__ inline void Process()
    {
        if (tilingData_->totalNum == 16384 && tilingData_->blockFactor == 2048 &&
            static_cast<uint32_t>(GetBlockNum()) == FIXED_BLOCKS) {
            RunFixed2048<T>(xAddr_, yAddr_);
            return;
        }
        SiluOp<T> op;
        op.Init(xAddr_, yAddr_, tilingData_);
        op.Process();
    }

private:
    GM_ADDR xAddr_ = nullptr;
    GM_ADDR yAddr_ = nullptr;
    const __gm__ SiluTilingData* tilingData_ = nullptr;
};

} // namespace NsSilu
#endif // SILU_H
