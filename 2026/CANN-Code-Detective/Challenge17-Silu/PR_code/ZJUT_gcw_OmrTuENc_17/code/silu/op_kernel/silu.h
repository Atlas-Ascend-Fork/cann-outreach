/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 *
 * 计算公式：y = x * sigmoid(x)
 * 复合计算（Sigmoid + Mul），输出 Tensor 复用为中间结果，无需额外临时 Tensor
 *
 * 切分约定（与 tiling 侧一致）：
 *   1. 每核处理 blockLength 个元素，最后一个核取余量，各核元素数之和 == totalLength；
 *   2. 单次 UB 处理 tileLength = blockLength / tileNum / BUFFER_NUM 个元素，
 *      循环 tileNum × BUFFER_NUM 次正好覆盖整核长度；
 *   3. 输入与输出共用同一个偏移 blockLength * blockIdx，两路必须完全对齐；
 *   4. Sigmoid 的结果直接落在输出 Tensor 上，再与输入做 Mul，省掉临时 Tensor。
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1; // 每队列 buffer 块数（双缓冲）

template <typename DT_X>
class Silu {
public:
    __aicore__ inline Silu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
    {
        // 1. 计算每核处理的数据长度（多核并行），最后一个核取余量，保证 Σ 各核 == totalLength
        int64_t totalLength = static_cast<int64_t>(tilingData->totalLength);
        int64_t blockNum = static_cast<int64_t>(AscendC::GetBlockNum());
        if (blockNum < 1) {
            blockNum = 1;
        }
        int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        int64_t blockLength = totalLength / blockNum;
        int64_t coreLength = blockLength;
        if (blockIdx == blockNum - 1) {
            coreLength = totalLength - blockLength * (blockNum - 1);
        }

        // 2. 单核内分块数：若每块不足 1 个元素，逐次折半，避免 InitBuffer(0) 与 0 长度搬运
        int64_t tileNum = static_cast<int64_t>(tilingData->tileNum);
        if (tileNum < 1) {
            tileNum = 1;
        }
        while (tileNum > 1 && (coreLength / tileNum / BUFFER_NUM) <= 0) {
            tileNum >>= 1;
        }
        int64_t tileLength = coreLength / tileNum / BUFFER_NUM;
        if (tileLength <= 0) {
            this->valid = false;
            return;
        }
        this->valid = true;
        this->tileNum = static_cast<uint32_t>(tileNum);
        this->tileLength = static_cast<uint32_t>(tileLength);

        // 3. 设置每个核的 Global Memory 起始地址（关键的多核切分逻辑），两路共用同一个偏移
        int64_t offset = blockLength * blockIdx;
        inputGMX.SetGlobalBuffer((__gm__ DT_X*)x + offset, coreLength);
        outputGMY.SetGlobalBuffer((__gm__ DT_X*)y + offset, coreLength);

        // 4. 为输入队列与输出队列分配 UB 内存
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        if (!this->valid) {
            return;
        }
        // 循环次数 = tileNum × BUFFER_NUM（tileLength 已按 BUFFER_NUM 折半）
        int32_t loopCount = static_cast<int32_t>(this->tileNum) * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute();
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<DT_X> xLocal = inputQueueX.AllocTensor<DT_X>();
        DataCopy(xLocal, inputGMX[progress * this->tileLength], this->tileLength);
        inputQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute()
    {
        // y = x * sigmoid(x)：Sigmoid 结果先落进输出 Tensor，再与输入原地相乘
        LocalTensor<DT_X> xLocal = inputQueueX.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueueY.AllocTensor<DT_X>();

        AscendC::Sigmoid(yLocal, xLocal, this->tileLength);      // y = sigmoid(x)
        AscendC::Mul(yLocal, xLocal, yLocal, this->tileLength);  // y = x * sigmoid(x)

        outputQueueY.EnQue<DT_X>(yLocal);
        inputQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<DT_X> yLocal = outputQueueY.DeQue<DT_X>();
        DataCopy(outputGMY[progress * this->tileLength], yLocal, this->tileLength);
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;   // 输入 x
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY; // 输出 y

    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> outputGMY;

    uint32_t tileNum = 1;    // 单核内分块数
    uint32_t tileLength = 0; // 单核内每块元素数
    bool valid = false;      // 当前核是否有数据要处理
};

} // namespace NsSilu
#endif // SILU_H
