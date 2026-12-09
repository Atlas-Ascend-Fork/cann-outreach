/*!
 * \file relu_custom.cpp
 * \brief Relu 算子 Kernel 侧实现（Ascend C）
 *
 * 算子: ReluCustom, y = max(0, x)，逐元素计算
 * 输入 x: 4D [N4, N3, N2, N1], ND 格式, float16
 * 输出 y: 与 x 同 shape、同 dtype
 *
 * 实现方式: DataCopy 搬入 -> AscendC::Relu 向量计算 -> DataCopy 搬出；
 * 总元素数非 32 倍数的尾部（< 32 个元素）由 0 号核以标量方式处理。
 */
#include <cstdint>

#include "kernel_operator.h"
#include "relu_custom_tiling.h"

using namespace AscendC;

namespace NsRelu {

constexpr uint32_t VEC_SIZE = 32;  // 一个向量含 half 元素个数（512bit）

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluCustomTilingData &tilingData)
    {
        this->mainLen = tilingData.mainLen;
        this->tailLen = tilingData.tailLen;
        this->blockLen = tilingData.blockLen;
        this->tileLength = tilingData.tileLength;

        xGlobal.SetGlobalBuffer((__gm__ half *)x);
        yGlobal.SetGlobalBuffer((__gm__ half *)y);

        // UB 缓冲：单队列深度 1，单 Tile 最大 64KB；双队列共 128KB
        uint32_t initLen = (this->tileLength == 0) ? VEC_SIZE : this->tileLength;
        pipe.InitBuffer(inQueue, 1, initLen * sizeof(half));
        pipe.InitBuffer(outQueue, 1, initLen * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        // 本核负责数据的起始偏移（元素数）
        uint32_t coreOffset = this->blockLen * GetBlockIdx();
        if (coreOffset < this->mainLen) {
            uint32_t end = coreOffset + this->blockLen;
            if (end > this->mainLen) {
                end = this->mainLen;  // 末块可能不足 blockLen
            }
            // 按 Tile 循环处理本核数据，各段长度均为 32 的倍数
            uint32_t offset = coreOffset;
            while (offset < end) {
                uint32_t len = end - offset;
                if (len > this->tileLength) {
                    len = this->tileLength;
                }
                CopyIn(offset, len);
                Compute(len);
                CopyOut(offset, len);
                offset += len;
            }
        }
        // 尾部（< 32 个元素）由 0 号核标量处理
        if (GetBlockIdx() == 0 && this->tailLen > 0) {
            ComputeTail();
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueue.AllocTensor<half>();
        DataCopy(xLocal, xGlobal[offset], length);
        inQueue.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<half> xLocal = inQueue.DeQue<half>();
        LocalTensor<half> yLocal = outQueue.AllocTensor<half>();
        // ReLU: y = max(0, x)
        Relu(yLocal, xLocal, static_cast<int32_t>(length));
        outQueue.EnQue(yLocal);
        inQueue.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> yLocal = outQueue.DeQue<half>();
        DataCopy(yGlobal[offset], yLocal, length);
        outQueue.FreeTensor(yLocal);
    }

    __aicore__ inline void ComputeTail()
    {
        const __gm__ half *xGm = xGlobal[this->mainLen];
        __gm__ half *yGm = yGlobal[this->mainLen];
        for (uint32_t i = 0; i < this->tailLen; i++) {
            half v = xGm[i];
            yGm[i] = (v > half(0)) ? v : half(0);
        }
    }

    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQueue;
    TQue<TPosition::VECOUT, 1> outQueue;
    GlobalTensor<half> xGlobal;
    GlobalTensor<half> yGlobal;

    uint32_t mainLen = 0;
    uint32_t tailLen = 0;
    uint32_t blockLen = 0;
    uint32_t tileLength = 0;
};

} // namespace NsRelu

extern "C" __global__ __aicore__ void relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // ReLU 为纯 Vector 计算
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // 注册并解析 Host 侧 Tiling 数据
    REGISTER_TILING_DEFAULT(ReluCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    NsRelu::KernelRelu op;
    op.Init(x, y, tilingData);
    op.Process();
}
