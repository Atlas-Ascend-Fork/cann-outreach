/*!
 * \file relu_ascendc.cpp
 * \brief Relu 算子 Kernel 侧 AscendC 实现
 *
 * 逐元素计算 y = max(0, x)，float16，ND 格式，4 维 Shape [N4, N3, N2, N1]。
 * 编程范式：CopyIn -> Compute -> CopyOut 三级流水，双缓冲（BUFFER_NUM = 2）。
 */

#include "kernel_operator.h"

#include "relu_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 每个队列的缓冲深度，2 表示双缓冲

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    /*!
     * \brief 初始化：解析 TilingData、设置各核 GM 起始地址、分配 UB 双缓冲
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const optiling::TilingData& tilingData)
    {
        totalLength_ = tilingData.totalLength;
        blockLength_ = tilingData.blockLength;
        tileLength_ = tilingData.tileLength;

        // 当前核负责的数据区间 [startIdx_, startIdx_ + currentTotal_)
        uint32_t startIdx = blockLength_ * GetBlockIdx();
        if (startIdx >= totalLength_) {
            // 总量小于核数时，部分核无数据需要处理
            currentTotal_ = 0;
            return;
        }
        currentTotal_ = totalLength_ - startIdx;
        if (currentTotal_ > blockLength_) {
            currentTotal_ = blockLength_;
        }

        xGm_.SetGlobalBuffer((__gm__ half*)x + startIdx, currentTotal_);
        yGm_.SetGlobalBuffer((__gm__ half*)y + startIdx, currentTotal_);

        // 为输入输出队列分配 UB 双缓冲（单位：字节）
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileLength_ * sizeof(half));
    }

    /*!
     * \brief 核心处理：核内按分片循环，逐分片处理并处理尾块
     */
    __aicore__ inline void Process()
    {
        uint32_t progress = 0;
        while (progress < currentTotal_) {
            uint32_t curLen = tileLength_;
            if (curLen > currentTotal_ - progress) {
                curLen = currentTotal_ - progress; // 尾块
            }
            CopyIn(progress, curLen);
            Compute(curLen);
            CopyOut(progress, curLen);
            progress += curLen;
        }
    }

private:
    /*!
     * \brief 搬入：GM -> UB
     */
    __aicore__ inline void CopyIn(uint32_t progress, uint32_t curLen)
    {
        // 从 VECIN 队列申请输入 Tensor
        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        // 搬入当前分片
        DataCopy(xLocal, xGm_[progress], curLen);
        // 进入队列，等待计算
        inQueueX_.EnQue(xLocal);
    }

    /*!
     * \brief 计算：y = max(0, x)
     */
    __aicore__ inline void Compute(uint32_t curLen)
    {
        // 从 VECIN 队列取出输入 Tensor
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        // 从 VECOUT 队列申请输出 Tensor
        LocalTensor<half> yLocal = outQueueY_.AllocTensor<half>();

        // 调用向量指令逐元素计算 ReLU
        Relu(yLocal, xLocal, curLen);

        // 输出进入 VECOUT 队列
        outQueueY_.EnQue(yLocal);
        // 输入 Tensor 使用完毕，释放
        inQueueX_.FreeTensor(xLocal);
    }

    /*!
     * \brief 搬出：UB -> GM
     */
    __aicore__ inline void CopyOut(uint32_t progress, uint32_t curLen)
    {
        // 从 VECOUT 队列取出输出 Tensor
        LocalTensor<half> yLocal = outQueueY_.DeQue<half>();
        // 搬出当前分片
        DataCopy(yGm_[progress], yLocal, curLen);
        // 释放输出 Tensor
        outQueueY_.FreeTensor(yLocal);
    }

private:
    // Pipe 内存管理对象
    TPipe pipe_;
    // 输入队列，VECIN 表示矢量编程搬入数据的逻辑位置
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    // 输出队列，VECOUT 表示矢量编程搬出数据的逻辑位置
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    // 输入输出 Global Memory 管理对象
    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;

    uint32_t totalLength_ = 0;  // 总元素数量
    uint32_t blockLength_ = 0;  // 每个核处理的元素数量
    uint32_t currentTotal_ = 0; // 当前核实际处理的元素数量（含尾块）
    uint32_t tileLength_ = 0;   // 每个分片的元素数量
};

/*!
 * \brief Relu 核函数入口
 * 参数顺序固定为：输入、输出、workspace、tiling
 */
extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // 获取 Host 侧传入的 Tiling 参数
    GET_TILING_DATA(tilingData, tiling);
    KernelRelu op;
    op.Init(x, y, tilingData);
    if (TILING_KEY_IS(1)) {
        // 完成算子实现的核心逻辑
        op.Process();
    }
}
