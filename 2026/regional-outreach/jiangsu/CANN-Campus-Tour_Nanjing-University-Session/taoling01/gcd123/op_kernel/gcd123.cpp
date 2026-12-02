#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t DIM_NUM = 4;
constexpr uint32_t TILE_LENGTH = 128;  // 每次循环处理的元素数（fp16，128 对齐 256B）

/**
 * Gcd123 Kernel：
 * 输入 self、other 为广播对齐后的 4 维 float16 张量（Host 侧已校验并记录 shape），
 * 逐元素求最大公约数，结果写入 out。
 * 算法：对每个元素对 (a, b) 采用欧几里得算法：
 *   gcd(a, b) = gcd(b, a mod b)，直到 b 为 0；按浮点实现（fmod）处理 float16。
 */
class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}
    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                uint32_t totalNum, uint32_t blockNum, uint32_t blockTail) {
        this->totalNum_ = totalNum;
        this->blockNum_ = blockNum;
        this->blockTail_ = blockTail;
        // 当前核处理的元素区间 [blockId * blockTail, min(totalNum, (blockId+1) * blockTail))
        this->blockId_ = GetBlockIdx();
        this->start_ = this->blockId_ * blockTail;
        this->end_ = (this->start_ + blockTail) < totalNum ? (this->start_ + blockTail) : totalNum;

        selfGm_.SetGlobalBuffer((__gm__ half *)self);
        otherGm_.SetGlobalBuffer((__gm__ half *)other);
        outGm_.SetGlobalBuffer((__gm__ half *)out);
        pipe_.InitBuffer(inQueueSelf_, 2, TILE_LENGTH * sizeof(half));
        pipe_.InitBuffer(inQueueOther_, 2, TILE_LENGTH * sizeof(half));
        pipe_.InitBuffer(outQueue_, 2, TILE_LENGTH * sizeof(half));
    }

    __aicore__ inline void Process() {
        if (start_ >= end_) {
            return;
        }
        uint32_t count = end_ - start_;
        // 分块循环处理，每次 TILE_LENGTH 个元素
        for (uint32_t offset = start_; offset < end_; offset += TILE_LENGTH) {
            uint32_t len = (offset + TILE_LENGTH) <= end_ ? TILE_LENGTH : (end_ - offset);
            ComputePerTile(offset, len);
        }
        (void)count;
    }

private:
    __aicore__ inline void ComputePerTile(uint32_t offset, uint32_t len) {
        LocalTensor<half> selfLocal = inQueueSelf_.AllocTensor<half>();
        LocalTensor<half> otherLocal = inQueueOther_.AllocTensor<half>();
        LocalTensor<half> outLocal = outQueue_.AllocTensor<half>();

        DataCopy(selfLocal, selfGm_[offset], len * sizeof(half));
        DataCopy(otherLocal, otherGm_[offset], len * sizeof(half));
        inQueueSelf_.EnQue(selfLocal);
        inQueueOther_.EnQue(otherLocal);

        selfLocal = inQueueSelf_.DeQue<half>();
        otherLocal = inQueueOther_.DeQue<half>();

        // 逐元素欧几里得算法求最大公约数
        for (uint32_t i = 0; i < len; i++) {
            half a = selfLocal.GetValue(i);
            half b = otherLocal.GetValue(i);
            outLocal.SetValue(i, GcdHalf(a, b));
        }

        outQueue_.EnQue<half>(outLocal);
        outLocal = outQueue_.DeQue<half>();
        DataCopy(outGm_[offset], outLocal, len * sizeof(half));
        inQueueSelf_.FreeTensor(selfLocal);
        inQueueOther_.FreeTensor(otherLocal);
        outQueue_.FreeTensor(outLocal);
    }

    // 欧几里得算法：gcd(a, b) = gcd(b, a mod b)，b 为 0 时返回 a
    __aicore__ inline half GcdHalf(half a, half b) {
        a = a < (half)0 ? (half)-a : a;
        b = b < (half)0 ? (half)-b : b;
        while (b > (half)0) {
            half r = (half)fmodf((float)a, (float)b);
            a = b;
            b = r;
        }
        return a;
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> inQueueSelf_;
    TQue<QuePosition::VECIN, 2> inQueueOther_;
    TQue<QuePosition::VECOUT, 2> outQueue_;
    GlobalTensor<half> selfGm_;
    GlobalTensor<half> otherGm_;
    GlobalTensor<half> outGm_;

    uint32_t totalNum_ = 0;
    uint32_t blockNum_ = 1;
    uint32_t blockTail_ = 0;
    uint32_t blockId_ = 0;
    uint32_t start_ = 0;
    uint32_t end_ = 0;
};

extern "C" __global__ __aicore__ void Gcd123Kernel(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling) {
    if (GetBlockIdx() >= tilingData[1]) {
        return;
    }
    KernelGcd123 op;
    // tiling 结构在 Host 侧填充，此处按偏移解析
    __gm__ uint32_t *tilingData = (__gm__ uint32_t *)tiling;
    uint32_t totalNum = tilingData[0];
    uint32_t blockNum = tilingData[1];
    uint32_t blockTail = tilingData[2];
    op.Init(self, other, out, totalNum, blockNum, blockTail);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
// NPU 侧入口
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling) {
    Gcd123Kernel(self, other, out, tiling);
}
#else
// CPU 侧调试入口
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling) {
    Gcd123Kernel(self, other, out, tiling);
}
#endif
