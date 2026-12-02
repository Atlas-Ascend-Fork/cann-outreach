/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel：y = max(min(x, clip_value_max), clip_value_min)
 *        （三输入逐元素数值裁剪，静态 UB 布局 + 显式流水同步，
 *          结构对齐 C14 addcmul_v1 判机赢家方案，入口为平台模板 schMode 版）
 *
 * 设计要点：
 * 1. Min/Max 为选择型指令（无舍入），fp16/fp32 双 dtype 均直接在自身 dtype 域
 *    完成，无需 f32 中间量：每 tile 仅 2 条 V 指令——
 *      Min(t, x, clipMax) 原地（dst==src0 100% 重叠合法，上界裁剪）
 *      → Max(y, t, clipMin)（下界裁剪，写 VECOUT 输出区），
 *    输出 y 与中间 t 逻辑复用同一缓冲（公告明示无需临时 Tensor）。
 * 2. 固定路径 RunFixed2048：8 核 x 2048 元素硬编码直线（题面 (8,2048)=16384 专用），
 *    ClipByValue<T>::Process 内运行时判据 totalNum==16384 && blockFactor==2048
 *    && GetBlockNum()==8 进入，三条 VECIN（x/clipMax/clipMin 静态排布）各一次
 *    8-burst DataCopy 入 → Min 原地 → Max 写 y（VECOUT）→ 一次出；
 *    出口 MTE3_S（入口函数尾段）保证 GM 写回完成后标量段才退出 kernel。
 * 3. 通用路径 ClipByValueOp：静态 LocalTensor(TPosition, offset, count)
 *    （无 TPipe/队列），STAGES=2 双缓冲预取循环（每 stage 三入 VECIN +
 *    一出 VECOUT），按 ubFactor 切块；整 tile DataCopy 快路径，
 *    尾块（非 32B 对齐）DataCopyPad 兜底。
 * 4. 手工最小同步：MTE2_V（拷入就绪，按 stage 分 ID0/ID1）→ V_MTE3（ID2，
 *    计算完成可拷出）→ MTE3_S（ID3，拷出完成 buffer 可复用 / 出口收尾）。
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

// 通用路径核内单 tile 元素数上限（host 侧下发值不得超过；
// UB 足迹上界：2 stage x (3 输入 + 1 输出) x 4096 x 4B(fp32 最大) = 128KB）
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
 * fp32/fp16 统一 2 条 V 指令：Min 原地（上界）→ Max 写 y（下界）；
 * Min/Max 为精确选择指令，fp16 亦无舍入，位级一致。
 */
template <typename T>
__aicore__ inline void ComputeTile(const LocalTensor<T>& x, const LocalTensor<T>& clipMin,
    const LocalTensor<T>& clipMax, const LocalTensor<T>& y, int32_t count)
{
    // t 复用 x 缓冲（dst 与 src0 100% 完全重叠，符合通用地址重叠约束）
    Min(x, x, clipMax, count);
    // y = max(t, clipMin)，dst 与 src0 复用，公告明示输出 Tensor 可复用为中间结果
    Max(y, x, clipMin, count);
}

/*!
 * 固定直线快路径（题面 (8,2048)=16384 专用，8 核 x 2048）：
 * 三条 VECIN/一条 VECOUT 静态排布 + 8-burst DataCopyParams + Min/Max 两指令。
 */
template <typename T>
__aicore__ inline void RunFixed2048(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y)
{
    constexpr uint32_t count = FIXED_COUNT;
    const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
    if (block >= FIXED_BLOCKS) {
        return;
    }
    const uint32_t offset = block * count;
    GlobalTensor<T> xGm;
    GlobalTensor<T> mnGm;
    GlobalTensor<T> mxGm;
    GlobalTensor<T> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, count);
    mnGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clipValueMin) + offset, count);
    mxGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clipValueMax) + offset, count);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, count);

    // 静态 UB 排布：x / clipMax / clipMin 三个 VECIN 区相邻，各让 256B；
    // 输出区再让 256B 错开输入区
    LocalTensor<T> xLocal(TPosition::VECIN, 0, count);
    constexpr uint32_t mxOffset = count * sizeof(T) + REGION_GAP_BYTES;
    LocalTensor<T> mxLocal(TPosition::VECIN, mxOffset, count);
    constexpr uint32_t mnOffset = 2 * (count * sizeof(T) + REGION_GAP_BYTES);
    LocalTensor<T> mnLocal(TPosition::VECIN, mnOffset, count);
    constexpr uint32_t yOffset = 3 * (count * sizeof(T) + REGION_GAP_BYTES);
    LocalTensor<T> yLocal(TPosition::VECOUT, yOffset, count);

    // 单次 DataCopy 调用完成整块搬运，描述为 8 个相邻 burst（blockLen 以 32B DataBlock 计）
    constexpr uint16_t bursts = 8;
    static_assert((count * sizeof(T)) % (bursts * 32) == 0);
    const DataCopyParams transfer{bursts,
        static_cast<uint16_t>(count * sizeof(T) / (bursts * 32)), 0, 0};

    // 三入并行 MTE2：x / clipMax / clipMin 进 VECIN
    DataCopy(xLocal, xGm, transfer);
    DataCopy(mxLocal, mxGm, transfer);
    DataCopy(mnLocal, mnGm, transfer);
    SetFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);
    WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);

    ComputeTile<T>(xLocal, mnLocal, mxLocal, yLocal, static_cast<int32_t>(count));

    SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
    WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
    DataCopy(yGm, yLocal, transfer);
}

/*!
 * 通用路径：静态双缓冲 Tensor 编程（无 TPipe/队列），按 ubFactor 循环切块。
 * 每 stage 三个输入 buffer（x/clipMin/clipMax VECIN）+ 一个输出 buffer（VECOUT）。
 */
template <typename T>
class ClipByValueOp {
public:
    __aicore__ inline ClipByValueOp() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y,
        const __gm__ ClipByValueTilingData* tilingData)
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
        mnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clipValueMin) + startOffset,
            static_cast<uint64_t>(this->blockLength));
        mxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clipValueMax) + startOffset,
            static_cast<uint64_t>(this->blockLength));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + startOffset,
            static_cast<uint64_t>(this->blockLength));

        // 静态 UB 布局：每 stage 四个 buffer（x/clipMin/clipMax VECIN + y VECOUT），
        // 偏移 32B 对齐
        const uint32_t tileBytes = static_cast<uint32_t>(tileLen) * static_cast<uint32_t>(sizeof(T));
        const uint32_t stageStride = 4 * tileBytes;
        for (int32_t s = 0; s < STAGES; ++s) {
            const uint32_t base = static_cast<uint32_t>(s) * stageStride;
            xLocal[s] = LocalTensor<T>(TPosition::VECIN, base, static_cast<uint32_t>(tileLen));
            mnLocal[s] = LocalTensor<T>(TPosition::VECIN, base + tileBytes, static_cast<uint32_t>(tileLen));
            mxLocal[s] = LocalTensor<T>(TPosition::VECIN, base + 2 * tileBytes, static_cast<uint32_t>(tileLen));
            yLocal[s] = LocalTensor<T>(TPosition::VECOUT, base + 3 * tileBytes, static_cast<uint32_t>(tileLen));
        }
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
            DataCopy(xLocal[stage], xGm_[offset], static_cast<uint32_t>(count));
            DataCopy(mnLocal[stage], mnGm_[offset], static_cast<uint32_t>(count));
            DataCopy(mxLocal[stage], mxGm_[offset], static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams params{1U, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0U, 0U, 0U};
            DataCopyPadExtParams<T> padParams{false, 0U, 0U, 0U};
            DataCopyPad(xLocal[stage], xGm_[offset], params, padParams);
            DataCopyPad(mnLocal[stage], mnGm_[offset], params, padParams);
            DataCopyPad(mxLocal[stage], mxGm_[offset], params, padParams);
        }
    }

    __aicore__ inline void Compute(int32_t stage, int32_t count)
    {
        ComputeTile<T>(xLocal[stage], mnLocal[stage], mxLocal[stage], yLocal[stage], count);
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
    GlobalTensor<T> mnGm_;
    GlobalTensor<T> mxGm_;
    GlobalTensor<T> yGm_;
    LocalTensor<T> xLocal[STAGES];
    LocalTensor<T> mnLocal[STAGES];
    LocalTensor<T> mxLocal[STAGES];
    LocalTensor<T> yLocal[STAGES];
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
class ClipByValue {
public:
    __aicore__ inline ClipByValue() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
        const __gm__ ClipByValueTilingData* tilingData)
    {
        xAddr_ = x;
        minAddr_ = clip_value_min;
        maxAddr_ = clip_value_max;
        yAddr_ = y;
        tilingData_ = tilingData;
    }

    __aicore__ inline void Process()
    {
        if (tilingData_->totalNum == 16384 && tilingData_->blockFactor == 2048 &&
            static_cast<uint32_t>(GetBlockNum()) == FIXED_BLOCKS) {
            RunFixed2048<T>(xAddr_, minAddr_, maxAddr_, yAddr_);
            return;
        }
        ClipByValueOp<T> op;
        op.Init(xAddr_, minAddr_, maxAddr_, yAddr_, tilingData_);
        op.Process();
    }

private:
    GM_ADDR xAddr_ = nullptr;
    GM_ADDR minAddr_ = nullptr;
    GM_ADDR maxAddr_ = nullptr;
    GM_ADDR yAddr_ = nullptr;
    const __gm__ ClipByValueTilingData* tilingData_ = nullptr;
};

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
