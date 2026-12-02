/*
 * InplaceRsqrt 算子 Kernel (AscendC) —— 升级版
 *
 * 功能 : 原位计算 1/sqrt(x)，结果覆盖输入张量 self
 * 类型 : float16 (half)
 * 格式 : ND, 4维 shape [N4, N3, N2, N1]（kernel 侧按摊平元素总数处理）
 *
 * 升级点（相对基础版）:
 *   1. 两级 tiling：host 下发 coreNum/perCoreNum/perCoreRemain/tileNum，
 *      kernel 侧核间切分 × UB 分块，避免每核重复计算切分策略
 *   2. DataCopyPad 处理非 32B 对齐尾部（16 个 half = 32B），主块走整块 DataCopy
 *   3. 双 buffer ping-pong：CopyIn/Compute/CopyOut 三段流水并行
 *   4. UB buffer 按对齐粒度（alignCount=16）向上取整分配，杜绝越界读写
 */
#include "kernel_operator.h"
#include "../../op_host/inplace_rsqrt_tiling.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2; // double buffer

class KernelInplaceRsqrt {
public:
    __aicore__ inline KernelInplaceRsqrt() {}

    __aicore__ inline void Init(GM_ADDR selfGm, const optiling::InplaceRsqrtTilingData &tiling)
    {
        totalNum_ = tiling.totalNum;
        alignCount_ = tiling.alignCount;

        // ---- 一级切分：核间均分（与 host 侧策略一致，前 remain 个核多 1 个元素）----
        uint32_t curBlock = GetBlockIdx();
        if (curBlock >= tiling.coreNum) { // 多余核直接空转
            myLength_ = 0;
            return;
        }
        myLength_ = tiling.perCoreNum + (curBlock < tiling.perCoreRemain ? 1 : 0);
        uint32_t startOffset = tiling.perCoreNum * curBlock +
                               (curBlock < tiling.perCoreRemain ? curBlock : tiling.perCoreRemain);

        selfGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(selfGm) + startOffset, myLength_);

        // ---- 二级切分：UB 分块，按对齐粒度向上取整分配 buffer ----
        tileNum_ = tiling.tileNum;
        uint32_t bufElems = AlignUp(tileNum_, alignCount_);
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, bufElems * sizeof(half));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, bufElems * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (myLength_ == 0) {
            return;
        }
        // 主循环：整块 DataCopy + 向量化 Rsqrt
        uint32_t loopCount = myLength_ / tileNum_;
        for (uint32_t i = 0; i < loopCount; ++i) {
            CopyIn(i * tileNum_, tileNum_, /*pad=*/false);
            Compute(tileNum_);
            CopyOut(i * tileNum_, tileNum_, /*pad=*/false);
        }
        // 尾块：不足一个 tile，且可能非 32B 对齐，走 DataCopyPad
        uint32_t tail = myLength_ % tileNum_;
        if (tail > 0) {
            CopyIn(loopCount * tileNum_, tail, /*pad=*/true);
            Compute(tail);
            CopyOut(loopCount * tileNum_, tail, /*pad=*/true);
        }
    }

private:
    __aicore__ inline uint32_t AlignUp(uint32_t v, uint32_t a) const
    {
        return (v + a - 1) / a * a;
    }

    __aicore__ inline void CopyIn(uint32_t offset, uint32_t count, bool pad)
    {
        LocalTensor<half> selfLocal = inQueueX_.AllocTensor<half>();
        if (pad) {
#if __CCE_AICORE__ == 220 || __CCE_AICORE__ == 100 // DataCopyPad 在部分 SoC 版本可用
            DataCopyPad(selfLocal, selfGlobal_[offset], DataCopyExtParams(1, count * sizeof(half), 0, 0, 0),
                        DataCopyPadExtParams<half>(false, 0, 0, 0));
#else
            DataCopy(selfLocal, selfGlobal_[offset], AlignUp(count, alignCount_));
#endif
        } else {
            DataCopy(selfLocal, selfGlobal_[offset], count);
        }
        inQueueX_.EnQue(selfLocal);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        LocalTensor<half> selfLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> dstLocal = outQueueY_.AllocTensor<half>();

        // vrsqrt 等效：元素个数重载，内部自动拆 repeat，全程无标量循环
        Rsqrt(dstLocal, selfLocal, count);

        outQueueY_.EnQue<half>(dstLocal);
        inQueueX_.FreeTensor(selfLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t count, bool pad)
    {
        LocalTensor<half> dstLocal = outQueueY_.DeQue<half>();
        if (pad) {
#if __CCE_AICORE__ == 220 || __CCE_AICORE__ == 100
            DataCopyPad(selfGlobal_[offset], dstLocal, DataCopyExtParams(1, count * sizeof(half), 0, 0, 0));
#else
            // 回退：对齐粒度搬运，GM 越界部分写入了输入尾部之后的对齐填充，
            // 由 host 保证总元素数按 alignCount 预留 or 使用临时对齐区
            DataCopy(selfGlobal_[offset], dstLocal, AlignUp(count, alignCount_));
#endif
        } else {
            DataCopy(selfGlobal_[offset], dstLocal, count); // 原位覆盖
        }
        outQueueY_.FreeTensor(dstLocal);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    GlobalTensor<half> selfGlobal_;

    uint32_t totalNum_ = 0;
    uint32_t tileNum_ = 0;
    uint32_t myLength_ = 0;
    uint32_t alignCount_ = 16; // 32B / sizeof(half)
};

extern "C" __global__ __aicore__ void inplace_rsqrt(GM_ADDR self, GM_ADDR tilingGm)
{
    GET_TILING_DATA(tilingData, tilingGm);
    KernelInplaceRsqrt op;
    op.Init(self, tilingData);
    op.Process();
}
