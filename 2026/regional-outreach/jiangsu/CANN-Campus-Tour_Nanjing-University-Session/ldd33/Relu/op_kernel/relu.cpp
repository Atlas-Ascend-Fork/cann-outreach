/**
 * @file relu.cpp
 * @brief Relu算子Kernel侧实现（AscendC）
 *
 * 功能：y = max(0, x)，逐元素计算
 * 规格：输入x、输出y各1个；4维shape [N4,N3,N2,N1]；float16；ND格式
 *
 * 编程范式：
 *   - 多核切分：Host侧Tiling将totalLength均分给NUM_BLOCKS个AICore，
 *     每核再切分为 tileNum × BUFFER_NUM 个block
 *   - 队列与内存管理：TPipe/TQue，双缓冲（BUFFER_NUM = 2）
 *   - 三段式流水线：CopyIn（GM->UB）→ Compute（AscendC::Relu）→ CopyOut（UB->GM）
 */
#include "kernel_operator.h"

#include "../op_host/relu_tiling.h"

// 双缓冲个数，必须与Host侧Tiling中的BUFFER_NUM一致
constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    // 初始化：计算本核数据量、设置GM缓冲区、分配UB队列
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        // 本核处理的元素个数（totalLength可被GetBlockNum()整除，由Host侧Tiling保证）
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // 每block的元素个数（整除性由Host侧Tiling保证）
        this->tileLength = this->blockLength / this->tileNum / BUFFER_NUM;
        ascendc_assert(this->tileLength != 0, "tileLength can not be zero.\n");

        // 设置本核的GM缓冲区，起始地址按核序号偏移
        xGm.SetGlobalBuffer((__gm__ T *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ T *)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);

        // 分配UB：每个队列持有BUFFER_NUM个双缓冲，每个缓冲tileLength个元素
        pipe.InitBuffer(inQueue, BUFFER_NUM, this->tileLength * sizeof(T));
        pipe.InitBuffer(outQueue, BUFFER_NUM, this->tileLength * sizeof(T));
    }

    // 主循环：CopyIn → Compute → CopyOut 三段式流水
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 将第progress块数据从GM搬入UB（输入队列）
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        AscendC::DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        inQueue.EnQue(xLocal);
    }

    // UB内逐元素计算 y = max(0, x)
    __aicore__ inline void Compute(int32_t progress)
    {
        AscendC::LocalTensor<T> xLocal = inQueue.DeQue<T>();
        AscendC::LocalTensor<T> yLocal = outQueue.AllocTensor<T>();
        AscendC::Relu(yLocal, xLocal, static_cast<int32_t>(this->tileLength));
        outQueue.EnQue(yLocal);
        // 释放输入tensor，供后续轮次复用
        inQueue.FreeTensor(xLocal);
    }

    // 将第progress块计算结果从UB搬出到GM
    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<T> yLocal = outQueue.DeQue<T>();
        AscendC::DataCopy(yGm[progress * this->tileLength], yLocal, this->tileLength);
        // 释放输出tensor，供后续轮次复用
        outQueue.FreeTensor(yLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueue;
    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> yGm;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
};

// Kernel入口：函数名必须与算子名一致（小写 relu）
extern "C" __global__ __aicore__ void relu(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *workspace,
                                           __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    // 注册TilingData结构体类型，并反序列化Host侧传入的tiling参数
    REGISTER_TILING_DEFAULT(ReluTilingData);
    GET_TILING_DATA(tilingData, tiling);

    // DTYPE_X由构建系统根据Host侧原型注册的输入0（float16）数据类型注入
    KernelRelu<DTYPE_X> op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}
