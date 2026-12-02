/*!
 * \file abs.h
 * \brief Abs 算子 kernel 类定义
 *
 * 免队列直写实现：LocalMemAllocator 静态分配单缓冲 + HardEvent 手工同步 + 原地计算。
 * 相比 TQue 流水线，省去队列事件管理与双份 UB 驻留，单 tile 小 shape 场景
 * （每核一次搬运即可完成）的固定开销显著更低。
 */

#ifndef ABS_H
#define ABS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "abs_tiling_data.h"
#include "abs_tiling_key.h"

namespace NsAbs {

using namespace AscendC;

// 单块 UB 预算：免队列仅 1 块 buffer，预留 1KB 系统空间后向下对齐
constexpr int64_t UB_USABLE_BYTES = 255 * 1024;

template <typename DT_X>
class Abs {
public:
    __aicore__ inline Abs() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData)
    {
        totalNum_ = tilingData->totalNum;
        blockFactor_ = tilingData->blockFactor;
        begin_ = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;

        // 空闲核（数据不足摊满全部核时）在 UB 分配前直接退出
        remain_ = totalNum_ - begin_;
        if (remain_ <= 0 || tilingData->ubFactor <= 0) {
            remain_ = 0;
            return;
        }
        if (remain_ > blockFactor_) {
            remain_ = blockFactor_;
        }

        inputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(x) + begin_, static_cast<uint64_t>(remain_));
        outputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(y) + begin_, static_cast<uint64_t>(remain_));

        // 防御性钳制：手工构造的 tiling（如 kernel UT）可能给出超出 UB 承载的 ubFactor
        int64_t ubBudget = UB_USABLE_BYTES / static_cast<int64_t>(sizeof(DT_X));
        int64_t ubLen = tilingData->ubFactor < ubBudget ? tilingData->ubFactor : ubBudget;
        ubFactor_ = static_cast<int64_t>(ubLen);
        // 静态 Tensor 编程：LocalMemAllocator 线性分配替代 TPipe/InitBuffer，
        // 省去 TPipe 创建与 buffer 池管理的运行时开销（官方称数百纳秒量级）
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
        inBuf_ = ubAlloc.Alloc<DT_X>(static_cast<uint32_t>(ubFactor_));
    }

    __aicore__ inline void Process()
    {
        // 单块快路径：本核负载一次搬完时免循环判断开销（本题 (8,2048) 8 核切分即此路径）
        if (remain_ <= ubFactor_) {
            RunOne(0, static_cast<int32_t>(remain_));
            return;
        }
        int64_t offset = 0;
        while (offset < remain_) {
            int64_t currentNum = remain_ - offset;
            if (currentNum > ubFactor_) {
                currentNum = ubFactor_;
            }
            RunOne(offset, static_cast<int32_t>(currentNum));
            offset += currentNum;
        }
    }

private:
    // 单块处理：GM -> UB（MTE2）-> 原地 Abs（V）-> GM（MTE3），
    // 仅保留两对最小合法事件同步，事件 ID 用专用枚举便于多块扩展
    enum SyncEvent : int { EVENT_SYNC = 0 };

    __aicore__ inline void RunOne(int64_t offset, int32_t num)
    {
        LocalTensor<DT_X> buf = inBuf_;
        // 按位与判 32B 对齐：避免标量取模（多周期除法指令）
        if ((static_cast<int32_t>(num * static_cast<int32_t>(sizeof(DT_X))) & 31) == 0) {
            DataCopy(buf, inputGM_[offset], static_cast<uint32_t>(num));
            SetFlag<HardEvent::MTE2_V>(EVENT_SYNC);
            WaitFlag<HardEvent::MTE2_V>(EVENT_SYNC);
            AscendC::Abs(buf, buf, num); // 原地计算：源目的同 tensor，UB 驻留减半
            SetFlag<HardEvent::V_MTE3>(EVENT_SYNC);
            WaitFlag<HardEvent::V_MTE3>(EVENT_SYNC);
            DataCopy(outputGM_[offset], buf, static_cast<uint32_t>(num));
        } else {
            // 非 32B 对齐尾块：DataCopyPad 兜底，保证任意合法 shape 正确
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(num * static_cast<int32_t>(sizeof(DT_X))), 0, 0, 0};
            DataCopyPadExtParams<DT_X> padParams{false, 0, 0, 0};
            DataCopyPad(buf, inputGM_[offset], copyParams, padParams);
            SetFlag<HardEvent::MTE2_V>(EVENT_SYNC);
            WaitFlag<HardEvent::MTE2_V>(EVENT_SYNC);
            AscendC::Abs(buf, buf, num);
            SetFlag<HardEvent::V_MTE3>(EVENT_SYNC);
            WaitFlag<HardEvent::V_MTE3>(EVENT_SYNC);
            DataCopyPad(outputGM_[offset], buf, copyParams);
        }
    }

private:
    LocalTensor<DT_X> inBuf_; // 静态分配的单缓冲：一次搬运一块，原地计算无需双驻留
    GlobalTensor<DT_X> inputGM_;
    GlobalTensor<DT_X> outputGM_;

    int64_t totalNum_ = 0;   // 总元素数
    int64_t blockFactor_ = 0; // 单核名义负载
    int64_t begin_ = 0;      // 本核起始偏移
    int64_t remain_ = 0;     // 本核实际元素数（末核截断）
    int64_t ubFactor_ = 0;   // 单块处理元素数
};

} // namespace NsAbs
#endif // ABS_H
