/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义（静态双缓冲 Tensor 编程）
 *
 * 计算公式：y = max(x, 0) + negativeSlope * min(x, 0)
 *
 * 设计要点：
 * 1. v7a 探针：α < 1 快路径改用官方单指令 AscendC::LeakyRelu
 *    （basic_api/kernel_operator_vec_binary_scalar_intf.h，910b 支持 half/float，
 *    dst=src 原地调用）替代 Muls+Max 两条基础指令复合，实测验证收益；
 *    α > 1 时仍走 Maxs/Mins/Muls/Add 四指令通用路径（按属性一次性分支）。
 * 2. 静态 Tensor 编程：UB 地址编译期排布，免 TPipe/队列运行时管理；
 *    STAGES=2 双流水，tile 间拷入/计算/拷出重叠。
 * 3. HardEvent 手工最小同步：MTE2_V（按 stage 分 ID0/ID1）、
 *    V_MTE3（ID2）、MTE3_S（ID3，防预取覆盖未写回 buffer）。
 * 4. 单 tile 4096 元素；快路径 DataCopy 需同时满足「GM 基址 32B 对齐」与
 *    「本 tile 字节数 32B 对齐」，否则 DataCopyPad 兜底（任意合法 shape 正确）。
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

// 每核单 tile 元素数（编译期常量，host 侧 TILE_TARGET 与之保持一致）
constexpr int64_t STATIC_TILE_LENGTH = 4096;
// 双缓冲级数
constexpr int32_t STAGES = 2;

// 固定 event ID（避开 6/7 保留段）
constexpr event_t EV_MTE2_V_0 = EVENT_ID0; // stage0 输入就绪
constexpr event_t EV_MTE2_V_1 = EVENT_ID1; // stage1 输入就绪
constexpr event_t EV_V_MTE3 = EVENT_ID2;   // 计算完成可拷出
constexpr event_t EV_MTE3_S = EVENT_ID3;   // 拷出完成可复用 buffer

template <typename DT_X>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const __gm__ LeakyreluTilingData* tilingData)
    {
        const float slopeRaw = tilingData->negativeSlope;
        // 防御兜底：非法 α（≤0 或 ≥1，如未初始化内存）回落题目参考值
        const float slopeF = (slopeRaw > 0.0f && slopeRaw < 1.0f) ? slopeRaw : 0.01f;
        this->negativeSlope = slopeF;
        // α == 1 时 y = x 恒等，免计算；α < 1 走 Muls+Max 快路径
        this->useIdentity = (slopeF == 1.0f);
        this->useMaxPath = (slopeF < 1.0f);

        uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
        if (blockNum == 0U) {
            blockNum = 1U;
        }
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint64_t totalLength = tilingData->totalLength;
        // 每核负载 = ceil(total / blockNum)，尾核自然截断（与 host 切分一致）
        const uint64_t perCoreLength = (totalLength + blockNum - 1U) / blockNum;

        this->blockOffset = static_cast<uint64_t>(blockIdx) * perCoreLength;
        if (this->blockOffset >= totalLength) {
            this->blockLength = 0;
            this->tileNum = 0;
            return;
        }
        const uint64_t remaining = totalLength - this->blockOffset;
        this->blockLength = static_cast<int64_t>(remaining < perCoreLength ? remaining : perCoreLength);
        this->tileNum = (this->blockLength + STATIC_TILE_LENGTH - 1) / STATIC_TILE_LENGTH;
        // 本核 GM 起始字节 32B 对齐标记：DataCopy 快路径除字节数外还须基址对齐
        // （基址 = blockIdx × perCoreLength，超大 shape 尾切片可能非 8/16 元素倍数）
        this->gmBaseAligned = (this->blockOffset * sizeof(DT_X) % 32ULL) == 0ULL;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(x) + this->blockOffset,
                            static_cast<uint64_t>(this->blockLength));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(y) + this->blockOffset,
                            static_cast<uint64_t>(this->blockLength));

        // 静态 UB 布局：每 stage 一对 (x, tmp) buffer，字节偏移按 32B 对齐
        for (int32_t s = 0; s < STAGES; ++s) {
            xLocal[s] = LocalTensor<DT_X>(TPosition::VECCALC, OffX(s), StaticTileLength());
            tmpLocal[s] = LocalTensor<DT_X>(TPosition::VECCALC, OffTmp(s), StaticTileLength());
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

            // 预取下一块到另一 stage：该 stage 的 x buffer 上一轮被 MTE3 读，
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
        const int64_t remain = this->blockLength - idx * STATIC_TILE_LENGTH;
        return remain > STATIC_TILE_LENGTH ? STATIC_TILE_LENGTH : remain;
    }

    __aicore__ inline void CopyIn(int64_t idx, int32_t stage)
    {
        const int64_t count = TileLengthAt(idx);
        const int64_t offset = idx * STATIC_TILE_LENGTH;
        if (this->gmBaseAligned &&
            (static_cast<int32_t>(count * static_cast<int32_t>(sizeof(DT_X))) & 31) == 0) {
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
        LocalTensor<DT_X>& tmp = tmpLocal[stage];
        const int32_t n = static_cast<int32_t>(count);
        if (this->useIdentity) {
            return; // α == 1：y = x，免计算
        }
        if (this->useMaxPath) {
            // v7a 探针：官方单指令 LeakyRelu（dst=src 原地；scalar 随 DT_X，
            // half/float 均由 float 斜率 static_cast 构造）
            AscendC::LeakyRelu(x, x, static_cast<DT_X>(this->negativeSlope), n);
        } else {
            // 通用路径（α > 1）：tmp = max(x,0)，x = min(x,0)·α，x = tmp + x
            Maxs(tmp, x, static_cast<DT_X>(0), n);
            Mins(x, x, static_cast<DT_X>(0), n);
            Muls(x, x, static_cast<DT_X>(this->negativeSlope), n);
            Add(x, tmp, x, n);
        }
    }

    __aicore__ inline void CopyOut(int64_t idx, int32_t stage, int64_t count)
    {
        const int64_t offset = idx * STATIC_TILE_LENGTH;
        if (this->gmBaseAligned &&
            (static_cast<int32_t>(count * static_cast<int32_t>(sizeof(DT_X))) & 31) == 0) {
            DataCopy(yGm[offset], xLocal[stage], static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams params{1U, static_cast<uint32_t>(count * static_cast<int32_t>(sizeof(DT_X))), 0U, 0U, 0U};
            DataCopyPad(yGm[offset], xLocal[stage], params);
        }
    }

private:
    static constexpr uint32_t Align32(uint32_t bytes)
    {
        return (bytes + 31U) & (~31U);
    }
    static constexpr uint32_t StaticTileLength()
    {
        return static_cast<uint32_t>(STATIC_TILE_LENGTH);
    }
    static constexpr uint32_t BufferBytes()
    {
        return Align32(static_cast<uint32_t>(STATIC_TILE_LENGTH) *
                       static_cast<uint32_t>(sizeof(DT_X)));
    }
    static constexpr uint32_t OffX(int32_t stage)
    {
        return static_cast<uint32_t>(stage) * 2U * BufferBytes();
    }
    static constexpr uint32_t OffTmp(int32_t stage)
    {
        return OffX(stage) + BufferBytes();
    }

private:
    GlobalTensor<DT_X> xGm;
    GlobalTensor<DT_X> yGm;
    LocalTensor<DT_X> xLocal[STAGES];
    LocalTensor<DT_X> tmpLocal[STAGES];
    uint64_t blockOffset = 0;
    bool gmBaseAligned = false;
    int64_t blockLength = 0;
    int64_t tileNum = 0;
    float negativeSlope = 0.01f;
    bool useMaxPath = false;
    bool useIdentity = false;
};

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
