/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 *
 * 双输入比较算子：y = (x1 <= x2) ? 1 : 0，输出 bool（uint8，1 字节/元素）。
 * 两条 TQue<VECIN> 队列 + 一条 TQue<VECOUT> 队列（按 1 字节/元素分配），
 * 四块 TBuf<VECCALC> 临时 Tensor（Compare 位流掩码、真/假值向量、Select 输出缓冲），
 * kernel 内通过 Compare + Select + Cast 数据通路实现：
 *   Compare（CMPMODE::LE）生成位打包掩码（1bit/元素）→ Duplicate 构造真/假值向量（T 域 1/0）
 *   → Select（VSEL_TENSOR_TENSOR_MODE）按掩码选择 → Cast 展开为 uint8 0/1 写入 bool 输出。
 * 关键约束：①Compare/Select 对非整 repeat 的尾块不可靠（fp32 每 repeat 64 个、fp16 每 repeat
 * 128 个），计算长度须向上取整到完整 repeat，回写时只拷出有效元素数；②位打包掩码不可按数值
 * 直接消费，唯一正确消费方式是 Select；③Cast 无 half->half、float->uint8 直跳实现，
 * float 路径须经 fp32 -> fp16 -> uint8 双跳。
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
    {
        // 多核数据切分：每核起始地址 = GetBlockIdx() * blockFactor，末核按剩余元素数收敛
        const int64_t start = static_cast<int64_t>(AscendC::GetBlockIdx()) * tilingData->blockFactor;
        const int64_t remaining = tilingData->totalNum - start;
        blockLength_ = remaining > tilingData->blockFactor ? tilingData->blockFactor : (remaining > 0 ? remaining : 0);
        ubLength_ = tilingData->ubFactor > 0 ? tilingData->ubFactor : (blockLength_ > 0 ? blockLength_ : 1);
        // 单块元素数钳制：控制 UB 占用（4096 为 128 的整数倍，满足整 repeat 约束）
        constexpr int64_t MAX_UB_CHUNK = 4096;
        if (ubLength_ > MAX_UB_CHUNK) {
            ubLength_ = MAX_UB_CHUNK;
        }
        // 将单块元素数向下对齐到 REPEAT_ELEMS（128）的整数倍并保证最小 128：
        // 使 Compute 中 calcNum（向上取整到完整 repeat）永不越过 ubLength_，
        // 从而无需在 Compute 内再做钳制（钳制会破坏整 repeat 计算契约）
        constexpr int64_t REPEAT_ELEMS_INIT = 128;
        ubLength_ = ubLength_ / REPEAT_ELEMS_INIT * REPEAT_ELEMS_INIT;
        if (ubLength_ < REPEAT_ELEMS_INIT) {
            ubLength_ = REPEAT_ELEMS_INIT;
        }

        // 两个输入按 GetBlockIdx() 设置每核 GM 起始地址；
        // 输出 GlobalTensor<uint8_t>（bool，1 字节/元素），与输入 dtype 解耦
        inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + start, blockLength_);
        inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + start, blockLength_);
        outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + start, blockLength_);

        // 两条 VECIN 队列（按输入 dtype 分配）与一条 VECOUT 队列（按 1 字节/元素分配，
        // UB 块按 32B 上取整）的双缓冲分配
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, (ubLength_ + 31) / 32 * 32);
        // 四块 VECCALC 临时 Tensor：Compare 位流掩码（按 32B 上取整分配）
        // + 真/假值向量（T 域，Duplicate 仅支持 half/int16/int32/float 等，uint8 不支持）
        // + Select 输出缓冲（T 域，独立缓冲避免一物二用）
        pipe.InitBuffer(tmpMaskBuf, (ubLength_ + 31) / 32 * 32);
        pipe.InitBuffer(tmpTrueBuf, ubLength_ * sizeof(T));
        pipe.InitBuffer(tmpFalseBuf, ubLength_ * sizeof(T));
        pipe.InitBuffer(tmpSelBuf, ubLength_ * sizeof(T));
        // float 路径需要 fp32 -> fp16 -> uint8 双跳 Cast 的中间缓冲
        if constexpr (sizeof(T) == sizeof(float)) {
            pipe.InitBuffer(tmpHalfBuf, ubLength_ * sizeof(half));
        }
    }

    __aicore__ inline void Process()
    {
        // 按 ubLength_ 推进直至覆盖每核全部数据（末块按剩余收敛），保证尾部数据不丢失
        for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
            const int64_t remaining = blockLength_ - offset;
            const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
            CopyIn(offset, currentNum);
            Compute(currentNum);
            CopyOut(offset, currentNum);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum)
    {
        // 两条 VECIN 队列的编排：两次 AllocTensor / DataCopyPad / EnQue
        DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
        DataCopyPadExtParams<T> padParams(false, 0, 0, static_cast<T>(0));
        LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
        LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
        DataCopyPad(x1Local, inputGMX1[progress], copyParams, padParams);
        DataCopyPad(x2Local, inputGMX2[progress], copyParams, padParams);
        inputQueueX1.EnQue(x1Local);
        inputQueueX2.EnQue(x2Local);
    }

    __aicore__ inline void Compute(int64_t currentNum)
    {
        // 按序 DeQue 两路输入
        LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
        LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
        LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();

        LocalTensor<uint8_t> maskLocal = tmpMaskBuf.Get<uint8_t>();
        LocalTensor<T> trueLocal = tmpTrueBuf.Get<T>();
        LocalTensor<T> falseLocal = tmpFalseBuf.Get<T>();
        LocalTensor<T> selLocal = tmpSelBuf.Get<T>();

        // Compare/Select 对非整 repeat 的尾块不可靠：计算长度向上取整到完整 repeat
        //（fp32 每 repeat 64 个、fp16 每 repeat 128 个），回写时只拷出有效元素数。
        // ubLength_ 已在 Init 中按 128 对齐，calcNum 上取整后必然不超过 ubLength_，无需钳制
        constexpr int64_t REPEAT_ELEMS = (sizeof(T) == 2) ? 128 : 64;
        int64_t calcNum = (currentNum + REPEAT_ELEMS - 1) / REPEAT_ELEMS * REPEAT_ELEMS;
        const uint32_t count = static_cast<uint32_t>(calcNum);

        // 1. Compare（CMPMODE::LE）：逐元素比较 x1 <= x2，生成位打包掩码（1bit/元素）
        Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, count);
        // 2. Duplicate 构造真/假值向量（T 域 1 / 0）
        Duplicate<T>(trueLocal, static_cast<T>(1), count);
        Duplicate<T>(falseLocal, static_cast<T>(0), count);
        // 3. Select（VSEL_TENSOR_TENSOR_MODE）：按掩码从真/假值向量中逐元素选择（T 域）
        Select(selLocal, maskLocal, trueLocal, falseLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        // 4. Cast 展开为 uint8 1/0 写入 bool 输出；float 路径经 fp32 -> fp16 -> uint8 双跳
        //   （Cast 无 half->half / float->uint8 直跳实现）
        if constexpr (sizeof(T) == sizeof(float)) {
            LocalTensor<half> halfLocal = tmpHalfBuf.Get<half>();
            Cast(halfLocal, selLocal, RoundMode::CAST_NONE, count);
            Cast(yLocal, halfLocal, RoundMode::CAST_NONE, count);
        } else {
            Cast(yLocal, selLocal, RoundMode::CAST_NONE, count);
        }

        outputQueueY.EnQue<uint8_t>(yLocal);
        inputQueueX1.FreeTensor(x1Local);
        inputQueueX2.FreeTensor(x2Local);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum)
    {
        LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
        DataCopyExtParams outParams(1, static_cast<uint32_t>(currentNum * sizeof(uint8_t)), 0, 0, 0);
        DataCopyPad(outputGMY[progress], yLocal, outParams);
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> tmpMaskBuf;  // 临时 Tensor：Compare 位流掩码
    TBuf<TPosition::VECCALC> tmpTrueBuf;  // 临时 Tensor：真值向量（T 域 1）
    TBuf<TPosition::VECCALC> tmpFalseBuf; // 临时 Tensor：假值向量（T 域 0）
    TBuf<TPosition::VECCALC> tmpSelBuf;   // Select 输出缓冲（T 域，独立缓冲避免一物二用）
    TBuf<TPosition::VECCALC> tmpHalfBuf;  // float 路径 fp32 -> fp16 -> uint8 双跳中间缓冲

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

} // namespace NsLessEqual
#endif // LESSEQUAL_H
