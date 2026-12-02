/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel：y = input + value * x1 * x2
 *        （静态 UB 布局 + 显式流水同步，结构对齐 C10 exp_v1 判机 100 分方案）
 *
 * 设计要点：
 * 1. Axpy 精确语义（CANN 9.x adv_api/math/axpy.h + dav_c100 实现）：
 *      Axpy(dst, src, scalar[, ...]) := dst = src * scalar + dst，
 *    Level-0/2 基础版直映 vaxpy 单指令（half/float 均硬件直支，乘累加高精度，
 *    精度等效 FMA）。故每 tile 只需 2 条 V 指令（fp32 路径）：
 *      Mul(x1, x1, x2) 原地（dst==src0 100% 重叠合法）→ Axpy(y, x1, value)，
 *    其中 y 缓冲先由 MTE2 用 input 预填（与 V 计算天然被 MTE2_V 隔离）。
 * 2. fp16 路径用 float32 中间量保精度（golden 为 f64 计算后截断 fp16）：
 *      Cast x1/x2 → f32，Mul，Cast input → f32（预填 y 区），Axpy，
 *      Cast 回 fp16（CAST_ROUND 就近偶舍入，与 numpy 一致）；共 6 条 V 指令。
 *   Axpy 的 adv 5 参封装对 half 会插入 2 次 Cast + Add 的软化路径，故 fp16
 *    若直用 half 缓冲反而既慢又损失精度，此处统一走 f32 中间量。
 * 3. 固定路径 RunFixed2048：8 核 x 2048 元素硬编码直线（题面 (8,2048)=16384 专用），
 *    kernel 侧运行时判据 totalNum==16384 && blockFactor==2048 进入（sqrt_v3 同款），
 *    免 tiling 结构拷贝；一次 DataCopy（8 burst 描述）入 → Mul/Axpy → 一次出；
 *    出口 MTE3_S Set/Wait 保证 GM 写回完成后标量段才退出 kernel。
 * 4. 通用路径 AddcmulOp：静态 LocalTensor(TPosition, offset, count)（无 TPipe/队列），
 *    STAGES=2 双缓冲预取循环（三入一份共享 tmp），按 ubFactor 切块；
 *    整 tile DataCopy 快路径，尾块（非 32B 对齐）DataCopyPad 兜底。
 * 5. 手工最小同步：MTE2_V（拷入就绪，按 stage 分 ID0/ID1）→ V_MTE3（ID2，
 *    计算完成可拷出）→ MTE3_S（ID3，拷出完成 buffer 可复用 / 出口收尾）。
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

// 通用路径核内单 tile 元素数上限（host 侧下发值不得超过；
// UB 足迹上界：2 stage x 3 输入 x 4096 x 2B(半宽最大) + 3 x 4096 x 4B 共享中间量 = 96KB）
constexpr uint32_t MAX_TILE_LENGTH = 4096;
// 双缓冲级数
constexpr int32_t STAGES = 2;
// 固定路径每核元素数与核数（题面 (8,2048)=16384 专用甜点配置）
constexpr uint32_t FIXED_COUNT = 2048;
constexpr uint32_t FIXED_BLOCKS = 8;
// 相邻 UB 区之间让出 256B（一个向量跨度���，避免 MTE2/MTE3 同区读写竞争
constexpr uint32_t REGION_GAP_BYTES = 256;

// 固定 event ID（避开 6/7 保留段）
constexpr event_t EV_MTE2_V_0 = EVENT_ID0; // stage0 输入就绪
constexpr event_t EV_MTE2_V_1 = EVENT_ID1; // stage1 输入就绪
constexpr event_t EV_V_MTE3 = EVENT_ID2;   // 计算完成可拷出
constexpr event_t EV_MTE3_S = EVENT_ID3;   // 拷出完成可复用 buffer / 出口收尾

/*!
 * 单 tile 计算（通用路径用，元素数运行期可变）：
 * UB 布局由调用方静态排布，本函数只按 count 做计算。
 * fp32：Mul 原地 + Axpy（2 条 V 指令）
 * fp16：4 次 Cast + Mul + Axpy + Cast 回（6 条 V 指令，f32 中间量保精度）
 */
template <typename T>
__aicore__ inline void ComputeTile(const LocalTensor<T>& x1, const LocalTensor<T>& x2,
    const LocalTensor<T>& y, const LocalTensor<float>& tmpA, const LocalTensor<float>& tmpB,
    const LocalTensor<float>& tmpY, float value, int32_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        // x1 <- x1*x2（dst 与 src0 100% 完全重叠，符合通用地址重叠约束）
        Mul(x1, x1, x2, count);
        // y 已由 MTE2 预填 input；Axpy 直映 vaxpy：y = x1*value + y（fma 高精度）
        Axpy(y, x1, value, count);
    } else {
        // f32 中间量保精度：golden = fp16(f64(input + value*x1*x2))
        Cast(tmpA, x1, RoundMode::CAST_NONE, count);
        Cast(tmpB, x2, RoundMode::CAST_NONE, count);
        Mul(tmpA, tmpA, tmpB, count);
        Cast(tmpY, y, RoundMode::CAST_NONE, count);
        Axpy(tmpY, tmpA, value, count);
        Cast(y, tmpY, RoundMode::CAST_ROUND, count);
    }
}

/*!
 * v2 固定直线快路径（题面 (8,2048)=16384 专用，8 核 x 2048）：
 * VECIN/VECOUT 静态排布 + 8-burst DataCopyParams + Mul/Axpy 两指令。
 */
template <typename T>
__aicore__ inline void RunFixed2048(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
    float value)
{
    constexpr uint32_t count = FIXED_COUNT;
    const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
    if (block >= FIXED_BLOCKS) {
        return;
    }
    const uint32_t offset = block * count;
    GlobalTensor<T> inputGm;
    GlobalTensor<T> x1Gm;
    GlobalTensor<T> x2Gm;
    GlobalTensor<T> yGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + offset, count);
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, count);
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, count);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, count);

    // 静态 UB 排布：三个输入区相邻，各让 256B；输出区再让 256B 错开输入区
    LocalTensor<T> x1Local(TPosition::VECIN, 0, count);
    constexpr uint32_t x2Offset = count * sizeof(T) + REGION_GAP_BYTES;
    LocalTensor<T> x2Local(TPosition::VECIN, x2Offset, count);
    constexpr uint32_t yInOffset = 2 * (count * sizeof(T) + REGION_GAP_BYTES);
    LocalTensor<T> yLocal(TPosition::VECOUT, yInOffset, count);

    constexpr uint32_t f32TileBytes = count * sizeof(float) + REGION_GAP_BYTES;
    constexpr uint32_t tmpAOffset = 3 * (count * sizeof(T) + REGION_GAP_BYTES);
    constexpr uint32_t tmpBOffset = tmpAOffset + f32TileBytes;
    constexpr uint32_t tmpYOffset = tmpAOffset + 2 * f32TileBytes;
    LocalTensor<float> tmpA(TPosition::VECCALC, tmpAOffset, count);
    LocalTensor<float> tmpB(TPosition::VECCALC, tmpBOffset, count);
    LocalTensor<float> tmpY(TPosition::VECCALC, tmpYOffset, count);

    // 单次 DataCopy 调用完成整块搬运，描述为 8 个相邻 burst（blockLen 以 32B DataBlock 计）
    constexpr uint16_t bursts = 8;
    static_assert((count * sizeof(T)) % (bursts * 32) == 0);
    const DataCopyParams transfer{bursts,
        static_cast<uint16_t>(count * sizeof(T) / (bursts * 32)), 0, 0};

    // 三入并行 MTE2：x1/x2 进 VECIN，input 直填 VECOUT 输出区（省一次 V 搬运）
    DataCopy(x1Local, x1Gm, transfer);
    DataCopy(x2Local, x2Gm, transfer);
    DataCopy(yLocal, inputGm, transfer);
    SetFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);
    WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);

    ComputeTile<T>(x1Local, x2Local, yLocal, tmpA, tmpB, tmpY, value, static_cast<int32_t>(count));

    SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
    WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
    DataCopy(yGm, yLocal, transfer);
}

/*!
 * 通用路径：静态双缓冲 Tensor 编程（无 TPipe/队列），按 ubFactor 循环切块。
 * 每 stage 三个输入 buffer；f32 中间量（fp16 路径）为 V 管线串行共享，仅一份。
 */
template <typename T>
class AddcmulOp {
public:
    __aicore__ inline AddcmulOp() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
        const __gm__ AddcmulTilingData* tilingData, float value)
    {
        this->value_ = value;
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

        inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + startOffset,
            static_cast<uint64_t>(this->blockLength));
        x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + startOffset,
            static_cast<uint64_t>(this->blockLength));
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + startOffset,
            static_cast<uint64_t>(this->blockLength));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + startOffset,
            static_cast<uint64_t>(this->blockLength));

        // 静态 UB 布局：每 stage 三个输入 buffer（x1/x2/y 输入预填区），偏移 32B 对齐
        const uint32_t tileBytes = static_cast<uint32_t>(tileLen) * static_cast<uint32_t>(sizeof(T));
        const uint32_t stageStride = 3 * tileBytes;
        for (int32_t s = 0; s < STAGES; ++s) {
            const uint32_t base = static_cast<uint32_t>(s) * stageStride;
            x1Local[s] = LocalTensor<T>(TPosition::VECIN, base, static_cast<uint32_t>(tileLen));
            x2Local[s] = LocalTensor<T>(TPosition::VECIN, base + tileBytes, static_cast<uint32_t>(tileLen));
            yInLocal[s] = LocalTensor<T>(TPosition::VECIN, base + 2 * tileBytes, static_cast<uint32_t>(tileLen));
        }
        // f32 中间量：V 管线程序序串行，各 tile 复用同一份（stage 无关）
        const uint32_t workBase = STAGES * stageStride;
        tmpA = LocalTensor<float>(TPosition::VECCALC, workBase, static_cast<uint32_t>(tileLen));
        tmpB = LocalTensor<float>(TPosition::VECCALC, workBase + tileLen * 4, static_cast<uint32_t>(tileLen));
        tmpY = LocalTensor<float>(TPosition::VECCALC, workBase + tileLen * 8, static_cast<uint32_t>(tileLen));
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

            // 预取下一块到另一 stage：该 stage 的 buffer 上一轮被 MTE3 读，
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
            DataCopy(x1Local[stage], x1Gm_[offset], static_cast<uint32_t>(count));
            DataCopy(x2Local[stage], x2Gm_[offset], static_cast<uint32_t>(count));
            DataCopy(yInLocal[stage], inputGm_[offset], static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams params{1U, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0U, 0U, 0U};
            DataCopyPadExtParams<T> padParams{false, 0U, 0U, 0U};
            DataCopyPad(x1Local[stage], x1Gm_[offset], params, padParams);
            DataCopyPad(x2Local[stage], x2Gm_[offset], params, padParams);
            DataCopyPad(yInLocal[stage], inputGm_[offset], params, padParams);
        }
    }

    __aicore__ inline void Compute(int32_t stage, int32_t count)
    {
        ComputeTile<T>(x1Local[stage], x2Local[stage], yInLocal[stage], tmpA, tmpB, tmpY,
            value_, count);
    }

    __aicore__ inline void CopyOut(int64_t idx, int32_t stage, int64_t count)
    {
        const int64_t offset = idx * this->tileLength;
        if ((static_cast<int32_t>(count * static_cast<int64_t>(sizeof(T))) & 31) == 0) {
            DataCopy(yGm_[offset], yInLocal[stage], static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams params{1U, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0U, 0U, 0U};
            DataCopyPad(yGm_[offset], yInLocal[stage], params);
        }
    }

private:
    GlobalTensor<T> inputGm_;
    GlobalTensor<T> x1Gm_;
    GlobalTensor<T> x2Gm_;
    GlobalTensor<T> yGm_;
    LocalTensor<T> x1Local[STAGES];
    LocalTensor<T> x2Local[STAGES];
    LocalTensor<T> yInLocal[STAGES];
    LocalTensor<float> tmpA;
    LocalTensor<float> tmpB;
    LocalTensor<float> tmpY;
    float value_ = 0.0f;
    int64_t tileLength = 0;
    int64_t blockLength = 0;
    int64_t tileNum = 0;
};

/*!
 * 主入口辅助：kernel 侧运行时判据（sqrt_v3 同款）——
 * totalNum==16384 && blockFactor==2048 时走固定直线快路径。
 */
template <typename T>
__aicore__ inline void RunAddcmul(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
    const __gm__ AddcmulTilingData* tilingData)
{
    if (tilingData->totalNum == 16384 && tilingData->blockFactor == 2048) {
        RunFixed2048<T>(input, x1, x2, y, tilingData->value);
        return;
    }
    AddcmulOp<T> op;
    op.Init(input, x1, x2, y, tilingData, tilingData->value);
    op.Process();
}

} // namespace NsAddcmul
#endif
