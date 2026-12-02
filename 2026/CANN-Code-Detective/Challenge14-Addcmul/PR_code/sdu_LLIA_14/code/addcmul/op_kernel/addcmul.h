/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *
 * y = input + value * x1 * x2
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

template <typename DT_X>
class Addcmul {
public:
    __aicore__ inline Addcmul() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
    {
        this->value = tilingData->value;

        uint32_t blockNum = AscendC::GetBlockNum();
        if (blockNum == 0) {
            blockNum = 1;
        }
        uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
        uint32_t totalLength = tilingData->totalLength;
        uint32_t baseBlockLength = totalLength / blockNum;
        uint32_t blockRemain = totalLength % blockNum;
        // 总长度不能整除核数时，把余下元素分配到前 blockRemain 个核。
        this->blockLength = baseBlockLength + (blockIdx < blockRemain ? 1 : 0);
        int64_t off = static_cast<int64_t>(baseBlockLength) * blockIdx +
                      (blockIdx < blockRemain ? blockIdx : blockRemain);

        inputGMInput.SetGlobalBuffer((__gm__ DT_X*)input + off, this->blockLength);
        inputGMX1.SetGlobalBuffer((__gm__ DT_X*)x1 + off, this->blockLength);
        inputGMX2.SetGlobalBuffer((__gm__ DT_X*)x2 + off, this->blockLength);
        outputGMY.SetGlobalBuffer((__gm__ DT_X*)y + off, this->blockLength);

        uint32_t tilesPerBlock = tilingData->tileNum * BUFFER_NUM;
        if (tilesPerBlock == 0) {
            tilesPerBlock = 1;
        }
        this->tileNum = tilesPerBlock;
        this->tileLength = this->blockLength / this->tileNum;
        this->tileRemain = this->blockLength % this->tileNum;
        // 尾块元素数不超过 tileLength，按二者较大值申请 buffer。
        uint32_t bufLength = this->tileLength > 0 ? this->tileLength : this->tileRemain;
        if (bufLength == 0) {
            bufLength = 1;
        }
        if (this->tileLength == 0) {
            // 元素数不足一个完整 tile：全部交由尾块处理，避免 0 长度搬运。
            this->tileNum = 0;
        }

        pipe.InitBuffer(inputQueueInput, BUFFER_NUM, bufLength * sizeof(DT_X));
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, bufLength * sizeof(DT_X));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, bufLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufLength * sizeof(DT_X));
        pipe.InitBuffer(tmpBuf, bufLength * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < static_cast<int32_t>(this->tileNum); i++) {
            CopyIn(i, this->tileLength);
            Compute(this->tileLength);
            CopyOut(i, this->tileLength);
        }
        // 尾块起点 = tileNum * tileLength，元素数 = tileRemain。
        if (this->tileRemain > 0) {
            int32_t tailProgress = static_cast<int32_t>(this->tileNum);
            CopyIn(tailProgress, this->tileRemain);
            Compute(this->tileRemain);
            CopyOut(tailProgress, this->tileRemain);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress, uint32_t count)
    {
        LocalTensor<DT_X> a = inputQueueInput.AllocTensor<DT_X>();
        LocalTensor<DT_X> b = inputQueueX1.AllocTensor<DT_X>();
        LocalTensor<DT_X> c = inputQueueX2.AllocTensor<DT_X>();
        DataCopy(a, inputGMInput[progress * this->tileLength], count);
        DataCopy(b, inputGMX1[progress * this->tileLength], count);
        DataCopy(c, inputGMX2[progress * this->tileLength], count);
        inputQueueInput.EnQue(a);
        inputQueueX1.EnQue(b);
        inputQueueX2.EnQue(c);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        LocalTensor<DT_X> a = inputQueueInput.DeQue<DT_X>();
        LocalTensor<DT_X> b = inputQueueX1.DeQue<DT_X>();
        LocalTensor<DT_X> c = inputQueueX2.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueueY.AllocTensor<DT_X>();
        LocalTensor<DT_X> tmp = tmpBuf.Get<DT_X>();

        int32_t cnt = static_cast<int32_t>(count);
        DT_X v = static_cast<DT_X>(this->value);

        AscendC::Mul(tmp, b, c, cnt);            // tmp = x1 * x2
        AscendC::Muls(tmp, tmp, v, cnt);         // tmp = value * x1 * x2
        AscendC::Add(yLocal, a, tmp, cnt);       // y = input + tmp

        outputQueueY.EnQue<DT_X>(yLocal);
        inputQueueInput.FreeTensor(a);
        inputQueueX1.FreeTensor(b);
        inputQueueX2.FreeTensor(c);
    }

    __aicore__ inline void CopyOut(int32_t progress, uint32_t count)
    {
        LocalTensor<DT_X> yLocal = outputQueueY.DeQue<DT_X>();
        DataCopy(outputGMY[progress * this->tileLength], yLocal, count);
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueInput;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> tmpBuf;

    GlobalTensor<DT_X> inputGMInput;
    GlobalTensor<DT_X> inputGMX1;
    GlobalTensor<DT_X> inputGMX2;
    GlobalTensor<DT_X> outputGMY;

    float value;
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileLength;
    uint32_t tileRemain;
};

} // namespace NsAddcmul
#endif // ADDCMUL_H
