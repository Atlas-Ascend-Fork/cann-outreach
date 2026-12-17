/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    // 复合计算临时 Tensor 队列（Max/Min/Mul/Add 中间结果）
    TQue<QuePosition::VECOUT, BUFFER_NUM> tmpQueue;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float negativeSlope_ = 0; // 属性 negative_slope 下发值
};

// 补全：具体的 kernel 逻辑（原 TODO）
template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    // 1. 属性 negativeSlope 经 tilingData 下发到 kernel 侧
    this->negativeSlope_ = tilingData->negativeSlope;

    // 2. 每核处理的数据长度（多核并行）
    // 真实多核：host 侧已按核数切分好（blockFactor），每核处理 blockFactor
    // 单核仿真（kernel UT：numBlocks=1）：GetBlockNum()==1 时本核处理全量 totalNum
    // ⚠️ 此分支为功能必需：无它则单核仿真只算 blockFactor/totalNum，大量元素未计算（Wrong Answer）
    int64_t totalNum = tilingData->totalNum;
    int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    if (blockNum <= 1) {
        this->blockLength_ = totalNum;
    } else {
        this->blockLength_ = tilingData->blockFactor;
    }
    // 单次 UB 循环处理的元素数
    this->ubLength_ = tilingData->ubFactor;
    // 3. 设置每个核的 Global Memory 起始地址（关键的多核切分逻辑）
    this->inputGMX.SetGlobalBuffer((__gm__ T*)x + this->blockLength_ * GetBlockIdx(), this->blockLength_);
    this->outputGMY.SetGlobalBuffer((__gm__ T*)y + this->blockLength_ * GetBlockIdx(), this->blockLength_);
    // 4. 为队列分配 UB 内存
    this->pipe.InitBuffer(this->inputQueueX, BUFFER_NUM, this->ubLength_ * sizeof(T));
    this->pipe.InitBuffer(this->outputQueueY, BUFFER_NUM, this->ubLength_ * sizeof(T));
    // 复合计算临时 Tensor（Max/Min/Mul/Add 中间结果）
    this->pipe.InitBuffer(this->tmpQueue, BUFFER_NUM, this->ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = this->inputQueueX.template AllocTensor<T>();
    DataCopy(xLocal, this->inputGMX[progress * this->ubLength_], currentNum);
    this->inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = this->inputQueueX.template DeQue<T>();
    LocalTensor<T> yLocal = this->outputQueueY.template AllocTensor<T>();
    // 临时 Tensor：保存负半轴中间结果 α * min(x, 0)
    LocalTensor<T> negLocal = this->tmpQueue.template AllocTensor<T>();

    // y = max(x, 0) + α * min(x, 0)
    // 1) 正半轴：yLocal = max(x, 0)
    Duplicate(yLocal, T(0), currentNum);
    Max(yLocal, xLocal, yLocal, currentNum);
    // 2) 负半轴：negLocal = α * min(x, 0)
    // 标量用 T(...) 构造：half 实例得 half 标量，float 实例得 float 标量，
    // 避免 static_cast<float> 在 T=half 时与模板参数冲突（重载要求 U 与 T 同类型）
    Duplicate(negLocal, T(0), currentNum);
    Min(negLocal, xLocal, negLocal, currentNum);
    Muls(negLocal, negLocal, T(this->negativeSlope_), currentNum);
    // 3) 合并：yLocal = yLocal + negLocal
    Add(yLocal, yLocal, negLocal, currentNum);

    this->outputQueueY.template EnQue<T>(yLocal);
    this->inputQueueX.FreeTensor(xLocal);
    this->tmpQueue.FreeTensor(negLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = this->outputQueueY.template DeQue<T>();
    DataCopy(this->outputGMY[progress * this->ubLength_], yLocal, currentNum);
    this->outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
{
    // 按 ubLength_ 分块循环，尾块用 currentNum 处理不足一 ub 块的余量
    // kernel 侧无 CeilDiv（host 工具），用原生算术：(a + b - 1) / b
    int64_t loopCount = (this->blockLength_ + this->ubLength_ - 1) / this->ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = this->blockLength_ - i * this->ubLength_;
        if (currentNum > this->ubLength_) {
            currentNum = this->ubLength_;
        }
        this->CopyIn(i, currentNum);
        this->Compute(currentNum);
        this->CopyOut(i, currentNum);
    }
}

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H