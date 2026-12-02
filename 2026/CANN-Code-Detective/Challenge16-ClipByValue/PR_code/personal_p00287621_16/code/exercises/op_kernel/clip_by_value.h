/*!
 * \file clip_by_value.h
 * \brief ClipByValue 核函数实现（p00287621 独立实现）
 *
 * 逐元素数值裁剪：y = max(min(x, clip_value_max), clip_value_min)
 * x / clip_value_min / clip_value_max 同 dtype（fp32 / fp16）、同形状，ND 布局。
 *
 * 实现要点：
 *   1) 三条 VECIN 队列（x / clip_value_min / clip_value_max）+ 一条 VECOUT
 *      队列，BUFFER_NUM = 2 双缓冲流水；
 *   2) 按题目要求复用挑战 13 的 Min / Max 指令连续两次裁剪：先
 *      Min(y, x, clipMax) 收上界，再 Max(y, y, clipMin) 收下界，输出
 *      Tensor 兼作中间结果，不申请任何临时缓冲 / TBuf；
 *   3) 搬运统一走 DataCopyPad 单一路径：入向只搬 cnt * sizeof(T) 有效
 *      字节，出向只写回有效字节，天然覆盖整块与尾块，无对齐分支；
 *   4) 每核起点 = GetBlockIdx() * blockLength，末核长度按 totalLength
 *      钳位，空核直接返回；
 *   5) 裁剪次序与 torch.clamp 一致（先上界后下界）；当
 *      clip_value_min > clip_value_max 时结果收敛为 clip_value_min。
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // Double Buffer 深度

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y,
        const ClipByValueTilingData* tilingData)
    {
        totalLength_ = static_cast<int64_t>(tilingData->totalLength);
        blockLength_ = static_cast<int64_t>(tilingData->blockLength);
        tileLength_ = static_cast<int64_t>(tilingData->tileLength);

        // 本核负责区间 [coreBase_, coreBase_ + coreLength_)，末核按总长钳位
        coreBase_ = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
        coreLength_ = totalLength_ - coreBase_;
        if (coreLength_ > blockLength_) {
            coreLength_ = blockLength_;
        }
        if (coreLength_ < 0) {
            coreLength_ = 0;
        }

        gmX_.SetGlobalBuffer((__gm__ T*)x, totalLength_);
        gmClipMin_.SetGlobalBuffer((__gm__ T*)clipValueMin, totalLength_);
        gmClipMax_.SetGlobalBuffer((__gm__ T*)clipValueMax, totalLength_);
        gmY_.SetGlobalBuffer((__gm__ T*)y, totalLength_);

        // UB 预算：4 条队列 x BUFFER_NUM x sizeof(T)，无临时缓冲
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(inQueueMin_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(inQueueMax_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileLength_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (coreLength_ <= 0 || tileLength_ <= 0) {
            return;
        }
        // CopyIn/CopyOut 使用全局 GM 绝对偏移（coreBase_ + 核内偏移），
        // 保证各核读写各自的 [coreBase_, coreBase_ + coreLength_) 区间
        for (int64_t offset = 0; offset < coreLength_; offset += tileLength_) {
            int64_t rest = coreLength_ - offset;
            uint32_t count = rest < tileLength_ ? static_cast<uint32_t>(rest) : static_cast<uint32_t>(tileLength_);
            CopyIn(coreBase_ + offset, count);
            Compute(count);
            CopyOut(coreBase_ + offset, count);
        }
    }

private:
    __aicore__ inline void MakeExtParams(uint32_t count, DataCopyExtParams& ext) const
    {
        ext.blockCount = 1;
        ext.blockLen = count * static_cast<uint32_t>(sizeof(T));
        ext.srcStride = 0;
        ext.dstStride = 0;
    }

    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        DataCopyExtParams ext;
        MakeExtParams(count, ext);
        DataCopyPadExtParams<T> padCfg;
        padCfg.isPad = false; // 尾块不补齐，向量化计算只作用于 count 个有效元素
        padCfg.leftPadding = 0;
        padCfg.rightPadding = 0;

        LocalTensor<T> xLocal = inQueueX_.template AllocTensor<T>();
        LocalTensor<T> minLocal = inQueueMin_.template AllocTensor<T>();
        LocalTensor<T> maxLocal = inQueueMax_.template AllocTensor<T>();
        DataCopyPad(xLocal, gmX_[offset], ext, padCfg);
        DataCopyPad(minLocal, gmClipMin_[offset], ext, padCfg);
        DataCopyPad(maxLocal, gmClipMax_[offset], ext, padCfg);
        inQueueX_.template EnQue<T>(xLocal);
        inQueueMin_.template EnQue<T>(minLocal);
        inQueueMax_.template EnQue<T>(maxLocal);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        LocalTensor<T> xLocal = inQueueX_.template DeQue<T>();
        LocalTensor<T> minLocal = inQueueMin_.template DeQue<T>();
        LocalTensor<T> maxLocal = inQueueMax_.template DeQue<T>();
        LocalTensor<T> yLocal = outQueueY_.template AllocTensor<T>();

        // 连续两次裁剪，输出 Tensor 复用为中间结果：
        // 1) y = min(x, clip_value_max) 上界
        // 2) y = max(y, clip_value_min) 下界（原地）
        Min<T>(yLocal, xLocal, maxLocal, count);
        Max<T>(yLocal, yLocal, minLocal, count);

        outQueueY_.template EnQue<T>(yLocal);
        inQueueX_.template FreeTensor<T>(xLocal);
        inQueueMin_.template FreeTensor<T>(minLocal);
        inQueueMax_.template FreeTensor<T>(maxLocal);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        DataCopyExtParams ext;
        MakeExtParams(count, ext);
        LocalTensor<T> yLocal = outQueueY_.template DeQue<T>();
        DataCopyPad(gmY_[offset], yLocal, ext);
        outQueueY_.template FreeTensor<T>(yLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueMin_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueMax_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    GlobalTensor<T> gmX_;
    GlobalTensor<T> gmClipMin_;
    GlobalTensor<T> gmClipMax_;
    GlobalTensor<T> gmY_;
    int64_t totalLength_ = 0;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
    int64_t coreBase_ = 0;
    int64_t coreLength_ = 0;
};

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
