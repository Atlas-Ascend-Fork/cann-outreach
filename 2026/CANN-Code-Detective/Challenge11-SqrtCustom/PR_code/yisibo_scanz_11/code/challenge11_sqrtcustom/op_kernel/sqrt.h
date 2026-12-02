/*!
 * \file sqrt.h
 * \brief Sqrt 算子 kernel 类定义（静态双缓冲 Tensor 编程，v5 骨架）
 *
 * 计算公式：y = sqrt(x)，输入约束 x ≥ 0（题目保证；x=0 时 0/极小值由 verify 探针覆盖）
 *
 * 设计要点：
 * 1. AscendC::Sqrt(x, x, n) 原地单指令（dst 与 src 100% 完全重叠，符合
 *    通用地址重叠约束），无需 tmp buffer，UB 占用减半。
 * 2. 静态 Tensor 编程：UB 地址编译期排布（stage * tileBytes 运行时偏移），
 *    免 TPipe/队列运行时管理；STAGES=2 双流水，tile 间拷入/计算/拷出重叠。
 * 3. HardEvent 手工最小同步：MTE2_V（按 stage 分 ID0/ID1）、
 *    V_MTE3（ID2）、MTE3_S（ID3，防预取覆盖未写回 buffer）。
 * 4. tileLength 由 host tiling 按 shape 大小下发（≤ MAX_TILE_LENGTH），
 *    单 tile 时（tileNum==1）循环自然退化为直线快路径：
 *    CopyIn → MTE2_V 同步 → Sqrt → V_MTE3 同步 → CopyOut，无多余事件。
 * 5. 整 tile 走 DataCopy 快路径；尾块（非 32B 对齐）DataCopyPad 兜底。
 */

#ifndef SQRT_H
#define SQRT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"

namespace NsSqrt {

using namespace AscendC;

// 核内单 tile 元素数上限（UB 足迹上界：2 stage × 16384 × 4B = 128KB < 192KB 可用 UB）
constexpr uint32_t MAX_TILE_LENGTH = 16384;
// 双缓冲级数
constexpr int32_t STAGES = 2;

// 固定 event ID（避开 6/7 保留段）
constexpr event_t EV_MTE2_V_0 = EVENT_ID0; // stage0 输入就绪
constexpr event_t EV_MTE2_V_1 = EVENT_ID1; // stage1 输入就绪
constexpr event_t EV_V_MTE3 = EVENT_ID2;   // 计算完成可拷出
constexpr event_t EV_MTE3_S = EVENT_ID3;   // 拷出完成可复用 buffer

// v2 固定直线快路径（题面 (8,2048)=16384 专用，8 核 × 2048）：
// VECIN/VECOUT 静态排布 + 8-burst DataCopyParams + 原地前 Sqrt 单指令。
// 判据（kernel 侧运行时检测）：totalLength==16384 且 blockFactor==2048。
template <typename DT_X>
__aicore__ inline void RunFixed2048(GM_ADDR x, GM_ADDR y)
{
    constexpr uint32_t count = 2048;
    const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
    if (block >= 8U) {
        return;
    }
    const uint32_t offset = block * count;
    GlobalTensor<DT_X> xGm;
    GlobalTensor<DT_X> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(x) + offset, count);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(y) + offset, count);
    LocalTensor<DT_X> xLocal(TPosition::VECIN, 0, count);
    // 输出区起点相对输入区末尾再让出 256B 向量跨度，避免 MTE2/MTE3 同区竞争
    constexpr uint32_t outputGapBytes = 256;
    LocalTensor<DT_X> yLocal(TPosition::VECOUT, count * sizeof(DT_X) + outputGapBytes, count);
    // 一次 DataCopy 完成整块搬运，描述为 8 段相邻突发（blockLen 单位为 32B DataBlock）
    constexpr uint16_t bursts = 8;
    static_assert((count * sizeof(DT_X)) % (bursts * 32) == 0);
    const DataCopyParams transfer{bursts,
        static_cast<uint16_t>(count * sizeof(DT_X) / (bursts * 32)), 0, 0};
    DataCopy(xLocal, xGm, transfer);
    SetFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);
    WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);
    AscendC::Sqrt(yLocal, xLocal, static_cast<int32_t>(count));
    SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
    WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
    DataCopy(yGm, yLocal, transfer);
}

template <typename DT_X>
class SqrtOp {
public:
    __aicore__ inline SqrtOp() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const __gm__ SqrtTilingData* tilingData)
    {
        // 防御兜底：tileLength 对齐到 32B 并夹取到编译期上界，未初始化内存也能安全回落
        constexpr uint32_t MAX_TILE = MAX_TILE_LENGTH;
        uint64_t tileLen = tilingData->tileLength;
        const uint32_t alignNum = static_cast<uint32_t>(32U / sizeof(DT_X));
        tileLen = tileLen / alignNum * alignNum;
        if (tileLen == 0U) {
            tileLen = static_cast<uint64_t>(alignNum) * 8U; // 至少 32B 有意义数据
        }
        if (tileLen > MAX_TILE) {
            tileLen = MAX_TILE;
        }
        this->tileLength = static_cast<int64_t>(tileLen);

        uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
        if (blockNum == 0U) {
            blockNum = 1U;
        }
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint64_t totalLength = tilingData->totalLength;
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

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(x) + startOffset,
                            static_cast<uint64_t>(this->blockLength));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(y) + startOffset,
                            static_cast<uint64_t>(this->blockLength));

        // 静态 UB 布局：每 stage 一个 x buffer（原地计算，无 tmp），偏移 32B 对齐
        const uint32_t tileBytes = static_cast<uint32_t>(tileLen) * static_cast<uint32_t>(sizeof(DT_X));
        for (int32_t s = 0; s < STAGES; ++s) {
            xLocal[s] = LocalTensor<DT_X>(TPosition::VECCALC,
                                          static_cast<uint32_t>(s) * tileBytes, static_cast<uint32_t>(tileLen));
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
            Compute(stage, TileLengthAt(i));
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
        if ((static_cast<int32_t>(count * static_cast<int32_t>(sizeof(DT_X))) & 31) == 0) {
            DataCopy(xLocal[stage], xGm[offset], static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams params{1U, static_cast<uint32_t>(count * static_cast<int32_t>(sizeof(DT_X))), 0U, 0U, 0U};
            DataCopyPadExtParams<DT_X> padParams{false, 0U, 0U, 0U};
            DataCopyPad(xLocal[stage], xGm[offset], params, padParams);
        }
    }

    __aicore__ inline void Compute(int32_t stage, int64_t count)
    {
        LocalTensor<DT_X>& x = xLocal[stage];
        // 原地单指令开方：dst 与 src 100% 完全重叠（通用地址重叠约束允许）
        AscendC::Sqrt(x, x, static_cast<int32_t>(count));
    }

    __aicore__ inline void CopyOut(int64_t idx, int32_t stage, int64_t count)
    {
        const int64_t offset = idx * this->tileLength;
        if ((static_cast<int32_t>(count * static_cast<int32_t>(sizeof(DT_X))) & 31) == 0) {
            DataCopy(yGm[offset], xLocal[stage], static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams params{1U, static_cast<uint32_t>(count * static_cast<int32_t>(sizeof(DT_X))), 0U, 0U, 0U};
            DataCopyPad(yGm[offset], xLocal[stage], params);
        }
    }

private:
    GlobalTensor<DT_X> xGm;
    GlobalTensor<DT_X> yGm;
    LocalTensor<DT_X> xLocal[STAGES];
    int64_t tileLength = 0;
    int64_t blockLength = 0;
    int64_t tileNum = 0;
};

} // namespace NsSqrt
#endif // SQRT_H
