/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 *
 * 计算公式：y = (x1 <= x2)，输出为 bool（1 字节/元素）
 * 系列首个输出类型与输入不同的算子：Compare 得到掩码 -> Select 选出 1/0 -> Cast 转为 uint8(bool)
 * 性能：每核单块大粒度 DMA（TILE_NUM=1），Select 直接产出 half，末尾仅一次 half->uint8 转换
 */

#ifndef LESS_EQUAL_H
#define LESS_EQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1; // 每队列 buffer 块数：多块会成倍增加小 DMA 次数，实测更慢

template <typename DT_X>
class LessEqual {
public:
    __aicore__ inline LessEqual() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
    {
        // 每核处理的数据长度（多核并行）
        this->blockLength = tilingData->totalLength / AscendC::GetBlockNum();
        this->tileNum = tilingData->tileNum;
        // 单次处理的元素数
        this->tileLength = this->blockLength / this->tileNum / BUFFER_NUM;
        // 每个核的 Global Memory 起始地址（输出 bool，1 字节/元素）
        int64_t offset = static_cast<int64_t>(this->blockLength) * AscendC::GetBlockIdx();
        inputGMX1.SetGlobalBuffer((__gm__ DT_X*)x1 + offset, this->blockLength);
        inputGMX2.SetGlobalBuffer((__gm__ DT_X*)x2 + offset, this->blockLength);
        outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + offset, this->blockLength);
        // 两条输入队列按输入 dtype 分配 UB
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        // 输出队列按 uint8 分配（bool 输出）
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(uint8_t));
        // 临时 Tensor：比较掩码 + 真值/假值 + 选择结果
        pipe.InitBuffer(maskBuf, this->tileLength / 8);
        // 选择结果统一用 half 承载，末尾只需一次 half -> uint8 转换
        pipe.InitBuffer(oneBuf, this->tileLength * sizeof(half));
        pipe.InitBuffer(zeroBuf, this->tileLength * sizeof(half));
        pipe.InitBuffer(selBuf, this->tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        // 循环次数 = tileNum × BUFFER_NUM（tileLength 已按 BUFFER_NUM 折算）
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute();
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<DT_X> x1Local = inputQueueX1.AllocTensor<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.AllocTensor<DT_X>();
        DataCopy(x1Local, inputGMX1[progress * this->tileLength], this->tileLength);
        DataCopy(x2Local, inputGMX2[progress * this->tileLength], this->tileLength);
        inputQueueX1.EnQue(x1Local);
        inputQueueX2.EnQue(x2Local);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<DT_X> x1Local = inputQueueX1.DeQue<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.DeQue<DT_X>();
        LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();
        LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
        // 比较掩码只取决于比较结果，与输入 dtype 无关；
        // Select 的输出类型可以独立于输入，直接产出 half，省掉 float -> half 的额外转换
        LocalTensor<half> oneLocal = oneBuf.Get<half>();
        LocalTensor<half> zeroLocal = zeroBuf.Get<half>();
        LocalTensor<half> selLocal = selBuf.Get<half>();
        // y = (x1 <= x2) ? 1 : 0
        AscendC::Duplicate(oneLocal, static_cast<half>(1.0f), this->tileLength);   // 真值 1
        AscendC::Duplicate(zeroLocal, static_cast<half>(0.0f), this->tileLength);  // 假值 0
        AscendC::Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, this->tileLength);
        AscendC::Select(selLocal, maskLocal, oneLocal, zeroLocal,
                        SELMODE::VSEL_TENSOR_TENSOR_MODE, this->tileLength);
        // 由 half 转换为 bool（uint8）输出，只需一次转换
        AscendC::Cast(yLocal, selLocal, RoundMode::CAST_RINT, this->tileLength);
        outputQueueY.EnQue<uint8_t>(yLocal);
        inputQueueX1.FreeTensor(x1Local);
        inputQueueX2.FreeTensor(x2Local);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
        DataCopy(outputGMY[progress * this->tileLength], yLocal, this->tileLength);
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> maskBuf;  // 临时：比较掩码
    TBuf<TPosition::VECCALC> oneBuf;   // 临时：真值 1（half）
    TBuf<TPosition::VECCALC> zeroBuf;  // 临时：假值 0（half）
    TBuf<TPosition::VECCALC> selBuf;   // 临时：选择结果（half）

    GlobalTensor<DT_X> inputGMX1;
    GlobalTensor<DT_X> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    uint32_t blockLength; // 每核处理的元素数
    uint32_t tileNum;     // 单核内分块数
    uint32_t tileLength;  // 单核内每块元素数
};

} // namespace NsLessEqual
#endif // LESS_EQUAL_H
