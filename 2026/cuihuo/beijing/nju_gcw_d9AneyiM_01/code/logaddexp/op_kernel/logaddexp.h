/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 *
 * 计算语义：z = log(exp(x) + exp(y))
 *
 * 直接按定义计算在 x/y 较大时会溢出为 inf，因此采用等价的 log-sum-exp 稳定形式：
 *   m = max(x, y)
 *   z = m + log(1 + exp(min(x, y) - m)) = m + log(1 + exp(-|x - y|))
 * 由于 min(x, y) - m = -|x - y| <= 0，exp 不会上溢；当 |x - y| 较大时
 * exp 下溢为 0，结果退化为 m，与数学极限一致。
 *
 * 任务划分采用 tile 交织（grid-stride）：第 b 个核依次处理编号 b, b + blockNum, ...
 * 的 tile，tile 大小由 host 侧 tiling 给定。这样同一时刻所有核访问的是 GM 上一段
 * 连续区间（而非各自一块远端首地址），HBM 行局部性更好；同时天然消除了尾核负载不均
 * （最多相差一个 tile），因此无需按核裁剪 blockLength。
 */

#ifndef LOGADDEXP_H
#define LOGADDEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logaddexp_tiling_data.h"
#include "logaddexp_tiling_key.h"

namespace NsLogaddexp {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t UB_BLOCK_BYTES = 32;   // DMA 对齐粒度

template <typename T>
class Logaddexp {
public:
    __aicore__ inline Logaddexp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t tileIdx, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t tileIdx, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t totalNum_ = 0;    // 全量元素数
    int64_t tileNum_ = 0;     // 全量数据切分出的 tile 总数
    int64_t blockNum_ = 1;    // 参与计算的核数（grid-stride 的步长）
    int64_t ubLength_ = 0;    // 单个 tile 的元素数（最后一个 tile 可能更小）
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    totalNum_ = static_cast<int64_t>(tilingData->totalNum);
    ubLength_ = static_cast<int64_t>(tilingData->ubFactor);
    if (ubLength_ <= 0) {
        ubLength_ = totalNum_ > 0 ? totalNum_ : 1;
    }
    tileNum_ = (totalNum_ + ubLength_ - 1) / ubLength_;
    blockNum_ = static_cast<int64_t>(AscendC::GetBlockNum());
    if (blockNum_ <= 0) {
        blockNum_ = 1;
    }

    // GM 按整张量寻址，具体偏移在 Process 中按 tile 编号算出
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum_);
    inputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum_);
    outputGMZ.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z), totalNum_);

    // x、y、z 三块 tensor 各开双缓冲，与 host 侧 ubFactor 的计算口径保持一致
    const int64_t bufferSize = ubLength_ * static_cast<int64_t>(sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferSize);
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, bufferSize);
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, bufferSize);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t tileIdx, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
    const int64_t offset = tileIdx * ubLength_;
    // 满 tile 的字节数天然按 32B 对齐，走普通 DataCopy：省掉 DataCopyPad 的
    // 对齐/补齐参数解析，MTE2 发起开销更小。只有全量数据的最后一个 tile 可能
    // 不对齐，此时用 DataCopyPad 由硬件完成补齐。
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % UB_BLOCK_BYTES == 0) {
        DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
        DataCopy(yLocal, inputGMY[offset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams = {1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))),
                                        0, 0, 0};
        DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
        DataCopyPad(yLocal, inputGMY[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();

    // zLocal = max(x, y)：同时作为结果累加的基址
    Max(zLocal, xLocal, yLocal, currentNum);
    // xLocal = min(x, y) - max(x, y) = -|x - y| <= 0，保证 exp 不上溢
    Min(xLocal, xLocal, yLocal, currentNum);
    Sub(xLocal, xLocal, zLocal, currentNum);
    // xLocal = log(1 + exp(-|x - y|))
    Exp(xLocal, xLocal, currentNum);
    Adds(xLocal, xLocal, static_cast<T>(1), currentNum);
    Ln(xLocal, xLocal, currentNum);
    // z = max(x, y) + log(1 + exp(-|x - y|))
    Add(zLocal, zLocal, xLocal, currentNum);

    outputQueueZ.EnQue<T>(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t tileIdx, int64_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    const int64_t offset = tileIdx * ubLength_;
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % UB_BLOCK_BYTES == 0) {
        DataCopy(outputGMZ[offset], zLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams = {1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))),
                                        0, 0, 0};
        DataCopyPad(outputGMZ[offset], zLocal, copyParams);
    }
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (tileNum_ <= 0 || ubLength_ <= 0) {
        return;
    }
    const int64_t blockIndex = static_cast<int64_t>(AscendC::GetBlockIdx());
    for (int64_t tileIdx = blockIndex; tileIdx < tileNum_; tileIdx += blockNum_) {
        const int64_t remain = totalNum_ - tileIdx * ubLength_;
        const int64_t currentNum = (remain < ubLength_) ? remain : ubLength_;
        CopyIn(tileIdx, currentNum);
        Compute(currentNum);
        CopyOut(tileIdx, currentNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H
