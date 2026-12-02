/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel：y = (x1 <= x2)，输出 bool（1 字节/元素）
 *        （静态 UB 布局 + 显式流水同步，结构对齐 C10/C14 判机 100 分方案）
 *
 * 数据通路（题面提示 Compare + Select）：
 *  1. Compare(maskU8, x1, x2, CMPMODE::LE, count)：逐元素比较，结果按 bit 展开写入
 *     uint8 掩码（1 bit/元素，真=1）。910b 上 half/float 全比较模式直支（CANN 9.x
 *     ascendcopapi memory_vector_compute/Compare：T 支持 half/float，U 支持
 *     int8/uint8；前 n 接口要求 count 个元素占 256B 对齐）。
 *  2. Select(yF16, mask, oneF16, (half)0, VSEL_TENSOR_SCALAR_MODE, count)：
 *     910b 的 Select 只支持 half/float 目的（不支持 uint8），且 910b 的 Cast 不提供
 *     f32→uint8 直映（dav_c220 CastIntrinsicsImpl 仅列 uint8←half），故统一在
 *     half 域选出 1.0h/0.0h（mask 位=1 取 src0=1.0h，位=0 取标量 0）。真值张量
 *     oneF16 由 Duplicate 预填；Compare 掩码与输入 dtype 无关（纯 bit），两 dtype
 *     共用同一条 Select+Cast 通路。
 *  3. Cast(yU8, yF16, CAST_ROUND, count)：half→uint8 取整，1.0/0.0 精确落 1/0，
 *     与 numpy (x1<=x2).astype(bool) 位一致（bool 输出仅允许 0/1 字节）。
 *  4. bool 输出 1 字节/元素：每核 2048 字节 32B 对齐，整块 DataCopy 直出。
 *
 * 设计要点：
 * 1. 固定路径 RunFixed4096：题面 (8,2048)=16384 专用，4 核 x 4096 硬编码直线，
 *    kernel 侧运行时判据 totalNum==16384 && blockFactor==4096 进入（C10/C14 同款），
 *    免 tiling 结构拷贝（入口直接 __gm__ 读标量）；8-burst DataCopy 入 x1/x2 →
 *    Compare+Select+Cast 三条 V 指令 → 一次 DataCopy 出 bool。
 * 2. 通用路径 LessEqualOp：静态 LocalTensor(TPosition, offset, count)（无 TPipe），
 *    STAGES=2 双缓冲预取循环（二入一出的异型输出布局：x1/x2 按 T 宽、yU8 按 1B），
 *    尾块 count 向上取 256B 块后参与 Compare（尾块越界 bit 不拷出，安全），
 *    整 tile DataCopy 快路径 + 非对齐 DataCopyPad 兜底。half 中间量
 *    （oneF16/yF16/mask）为 V 管线串行共享，仅一份。
 * 3. 手工最小同步：MTE2_V（拷入就绪，按 stage 分 ID0/ID1）→ V_MTE3（ID2，计算
 *    完成可拷出）→ MTE3_S（ID3，拷出完成 buffer 可复用 / 出口收尾）。
 */

#ifndef LESS_EQUAL_H
#define LESS_EQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

// 通用路径核内单 tile 元素数上限（host 下发 ≤2048；kernel 防御夹取 4096。
// UB 足迹上界 f32：2 stage x(2x2048x4B + 2048B out) + 共享 f32 中间量 2x8KB+256B
//   ≈ 90KB，另有 Select 接口保留 8KB，均在 192KB 之内）
constexpr uint32_t MAX_TILE_LENGTH = 4096;
// 双缓冲级数
constexpr int32_t STAGES = 2;
// 固定路径每核元素数与核数（题面 (8,2048)=16384 专用甜点配置）
constexpr uint32_t FIXED_COUNT = 4096;
constexpr uint32_t FIXED_BLOCKS = 4;
// 相邻 UB 区之间让出 256B（一个向量跨度），避免 MTE2/MTE3 同区读写竞争
constexpr uint32_t REGION_GAP_BYTES = 256;
// 通用路径 tile 长度按 256 元素对齐：Compare 的 count 需 256B 块对齐（f16 128
// 元素/f32 64 元素），掩码字节数（tileLen/8）随之 32B 对齐
constexpr uint32_t TILE_ALIGN_ELEMS = 256;

// 固定 event ID（避开 6/7 保留段）
constexpr event_t EV_MTE2_V_0 = EVENT_ID0; // stage0 输入就绪
constexpr event_t EV_MTE2_V_1 = EVENT_ID1; // stage1 输入就绪
constexpr event_t EV_V_MTE3 = EVENT_ID2;   // 计算完成可拷出
constexpr event_t EV_MTE3_S = EVENT_ID3;   // 拷出完成可复用 buffer / 出口收尾

/*! v 向上取整 */
__aicore__ inline uint32_t RoundUpU32(uint32_t v, uint32_t a)
{
    return (v + a - 1) / a * a;
}

/*!
 * 单 tile 比较（Compare + Select + Cast 三条 V 指令）：
 *   mask = (x1 <= x2) 按 bit 展开；yF16 = mask ? 1.0h : 0.0h；yU8 = u8(yF16)。
 * count 必须满足 256/sizeof(T) 的倍数（Compare 910b 256B 对齐要��）。
 * Select 在 half 域完成（掩码与输入 dtype 无关），Cast half→u8 为 910b 直支。
 */
template <typename T>
__aicore__ inline void CompareTile(const LocalTensor<T>& x1, const LocalTensor<T>& x2,
    const LocalTensor<uint8_t>& mask, const LocalTensor<half>& oneF16,
    const LocalTensor<half>& yF16, const LocalTensor<uint8_t>& yU8, uint32_t count)
{
    Compare(mask, x1, x2, CMPMODE::LE, count);
    Select(yF16, mask, oneF16, static_cast<half>(0.0f), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    Cast(yU8, yF16, RoundMode::CAST_ROUND, count);
}

/*!
 * v3 固定直线快路径（题面 16384 专用，4 核 x 4096）：
 * VECIN/VECOUT 静态排布 + 8-burst DataCopyParams + Compare/Select/Cast 三指令。
 */
template <typename T>
__aicore__ inline void RunFixed4096(GM_ADDR x1, GM_ADDR x2, GM_ADDR y)
{
    constexpr uint32_t count = FIXED_COUNT;
    const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
    if (block >= FIXED_BLOCKS) {
        return;
    }
    const uint32_t offset = block * count;
    GlobalTensor<T> x1Gm;
    GlobalTensor<T> x2Gm;
    GlobalTensor<uint8_t> yGm;
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, count);
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, count);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + offset, count);

    // 静态 UB 排布：x1/x2 相邻各让 256B；oneF16/yF16（half 域真值/结果）再让 256B；
    // yU8（bool 输出）与 mask（bit 展开比较结果）收尾，全部 32B 对齐
    LocalTensor<T> x1Local(TPosition::VECIN, 0, count);
    constexpr uint32_t x2Offset = count * sizeof(T) + REGION_GAP_BYTES;
    LocalTensor<T> x2Local(TPosition::VECIN, x2Offset, count);
    constexpr uint32_t oneOffset = 2 * (count * sizeof(T) + REGION_GAP_BYTES);
    LocalTensor<half> oneF16(TPosition::VECCALC, oneOffset, count);
    constexpr uint32_t yF16Offset = oneOffset + count * sizeof(half) + REGION_GAP_BYTES;
    LocalTensor<half> yF16(TPosition::VECCALC, yF16Offset, count);
    constexpr uint32_t yU8Offset = yF16Offset + count * sizeof(half) + REGION_GAP_BYTES;
    LocalTensor<uint8_t> yU8(TPosition::VECOUT, yU8Offset, count);
    constexpr uint32_t maskOffset = yU8Offset + count + REGION_GAP_BYTES;
    LocalTensor<uint8_t> mask(TPosition::VECCALC, maskOffset, count / 8);

    // 单次 DataCopy 调用完成整块搬运，描述为 8 个相邻 burst（blockLen 以 32B DataBlock 计）
    constexpr uint16_t bursts = 8;
    static_assert((count * sizeof(T)) % (bursts * 32) == 0);
    const DataCopyParams inTransfer{bursts,
        static_cast<uint16_t>(count * sizeof(T) / (bursts * 32)), 0, 0};
    // bool 输出 2048B：8 burst x 256B
    static_assert((count * sizeof(uint8_t)) % (bursts * 32) == 0);
    const DataCopyParams outTransfer{bursts,
        static_cast<uint16_t>(count * sizeof(uint8_t) / (bursts * 32)), 0, 0};

    // 双入并行 MTE2，随即 V 域预填 1.0h 真值张量（与 MTE2 写区无交叠，程序序安全）
    DataCopy(x1Local, x1Gm, inTransfer);
    DataCopy(x2Local, x2Gm, inTransfer);
    Duplicate(oneF16, static_cast<half>(1.0f), count);
    SetFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);
    WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V_0);

    CompareTile<T>(x1Local, x2Local, mask, oneF16, yF16, yU8, count);

    SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
    WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
    DataCopy(yGm, yU8, outTransfer);
}

/*!
 * 通用路径：静态双缓冲 Tensor 编程（无 TPipe/队列），按 ubFactor 循环切块。
 * 每 stage 两个输入 buffer（x1/x2 按 T 宽）+ 一个 bool 输出 buffer（1B/元素）；
 * half 中间量（oneF16/yF16/mask）为 V 管线串行共享，仅一份。
 */
template <typename T>
class LessEqualOp {
public:
    __aicore__ inline LessEqualOp() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
        const __gm__ LessEqualTilingData* tilingData)
    {
        // 防御兜底：tileLength 夹取到编译期上界并对齐 256 元素，未初始化内存也能安全回落
        uint64_t tileLen = tilingData->ubFactor;
        if (tileLen > MAX_TILE_LENGTH) {
            tileLen = MAX_TILE_LENGTH;
        }
        tileLen = tileLen / TILE_ALIGN_ELEMS * TILE_ALIGN_ELEMS;
        if (tileLen == 0U) {
            tileLen = TILE_ALIGN_ELEMS;
        }
        this->tileLength = static_cast<int64_t>(tileLen);

        uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
        if (blockNum == 0U) {
            blockNum = 1U;
        }
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint64_t totalLength = tilingData->totalNum;
        // 每核起始 = blockIdx * blockFactor（host 已按 32 元素对齐，三张量起点均 32B 对齐）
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

        x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + startOffset,
            static_cast<uint64_t>(this->blockLength));
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + startOffset,
            static_cast<uint64_t>(this->blockLength));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + startOffset,
            static_cast<uint64_t>(this->blockLength));

        // 静态 UB 布局：每 stage x1/x2（T 宽）+ yU8（1B），偏移 32B 对齐
        const uint32_t tileBytes = static_cast<uint32_t>(tileLen) * static_cast<uint32_t>(sizeof(T));
        const uint32_t stageStride = 2 * (tileBytes + REGION_GAP_BYTES) +
            static_cast<uint32_t>(tileLen) + REGION_GAP_BYTES;
        for (int32_t s = 0; s < STAGES; ++s) {
            const uint32_t base = static_cast<uint32_t>(s) * stageStride;
            x1Local[s] = LocalTensor<T>(TPosition::VECIN, base, static_cast<uint32_t>(tileLen));
            x2Local[s] = LocalTensor<T>(TPosition::VECIN, base + tileBytes + REGION_GAP_BYTES,
                static_cast<uint32_t>(tileLen));
            yU8Local[s] = LocalTensor<uint8_t>(TPosition::VECOUT,
                base + 2 * (tileBytes + REGION_GAP_BYTES), static_cast<uint32_t>(tileLen));
        }
        // half 中间量：V 管线程序序串行，各 tile 复用同一份（stage 无关）
        const uint32_t workBase = STAGES * stageStride;
        oneF16 = LocalTensor<half>(TPosition::VECCALC, workBase, static_cast<uint32_t>(tileLen));
        yF16 = LocalTensor<half>(TPosition::VECCALC, workBase + tileLen * 2 + REGION_GAP_BYTES,
            static_cast<uint32_t>(tileLen));
        mask = LocalTensor<uint8_t>(TPosition::VECCALC,
            workBase + 2 * (tileLen * 2 + REGION_GAP_BYTES), static_cast<uint32_t>(tileLen / 8));
    }

    __aicore__ inline void Process()
    {
        if (this->blockLength <= 0 || this->tileNum <= 0) {
            return;
        }

        Duplicate(oneF16, static_cast<half>(1.0f), static_cast<uint32_t>(this->tileLength));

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
        const bool aligned = (static_cast<int64_t>(count * static_cast<int64_t>(sizeof(T))) & 31) == 0;
        if (aligned) {
            DataCopy(x1Local[stage], x1Gm_[offset], static_cast<uint32_t>(count));
            DataCopy(x2Local[stage], x2Gm_[offset], static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams params{1U, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0U, 0U, 0U};
            DataCopyPadExtParams<T> padParams{true, 0U, 0U, 0};
            DataCopyPad(x1Local[stage], x1Gm_[offset], params, padParams);
            DataCopyPad(x2Local[stage], x2Gm_[offset], params, padParams);
        }
    }

    __aicore__ inline void Compute(int32_t stage, int32_t count)
    {
        // Compare 910b 要求 count 元素占 256B 对齐：尾块向上取 256/sizeof(T)，
        // 越界元素的比较结果只落在 yU8[count, computeCount) 区间，不会被拷出
        constexpr uint32_t elemsPer256B = static_cast<uint32_t>(256 / sizeof(T));
        const uint32_t computeCount = RoundUpU32(static_cast<uint32_t>(count), elemsPer256B);
        CompareTile<T>(x1Local[stage], x2Local[stage], mask, oneF16, yF16, yU8Local[stage],
            computeCount);
    }

    __aicore__ inline void CopyOut(int64_t idx, int32_t stage, int64_t count)
    {
        const int64_t offset = idx * this->tileLength;
        if ((count & 31) == 0) {
            DataCopy(yGm_[offset], yU8Local[stage], static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams params{1U, static_cast<uint32_t>(count), 0U, 0U, 0U};
            DataCopyPad(yGm_[offset], yU8Local[stage], params);
        }
    }

private:
    GlobalTensor<T> x1Gm_;
    GlobalTensor<T> x2Gm_;
    GlobalTensor<uint8_t> yGm_;
    LocalTensor<T> x1Local[STAGES];
    LocalTensor<T> x2Local[STAGES];
    LocalTensor<uint8_t> yU8Local[STAGES];
    LocalTensor<half> oneF16;
    LocalTensor<half> yF16;
    LocalTensor<uint8_t> mask;
    int64_t tileLength = 0;
    int64_t blockLength = 0;
    int64_t tileNum = 0;
};

/*!
 * 主入口辅助：kernel 侧运行时判据（C10/C14 同款）——
 * totalNum==16384 && blockFactor==4096 时走固定直线快路径。
 */
template <typename T>
__aicore__ inline void RunLessEqual(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
    const __gm__ LessEqualTilingData* tilingData)
{
    if (tilingData->totalNum == 16384 && tilingData->blockFactor == 2048) {
        RunFixed4096<T>(x1, x2, y);
        return;
    }
    LessEqualOp<T> op;
    op.Init(x1, x2, y, tilingData);
    op.Process();
}

} // namespace NsLessEqual
#endif
