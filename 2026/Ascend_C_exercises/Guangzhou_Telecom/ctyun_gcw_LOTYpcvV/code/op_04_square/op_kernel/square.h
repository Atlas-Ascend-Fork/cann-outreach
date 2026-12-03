/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file square.h
 * \brief Square 算子 kernel 类定义：y = x * x
 *
 * 多核切分：第 blockIdx 个核从 blockFactor * blockIdx 开始，
 *           处理 min(blockFactor, totalNum - blockFactor * blockIdx) 个元素；
 * 核内切分：按 ubFactor 分块循环，CopyIn -> Compute -> CopyOut；
 * Compute：AscendC::Mul（xLocal 同址连乘）。
 */

#ifndef SQUARE_H
#define SQUARE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "square_tiling_data.h"
#include "square_tiling_key.h"

namespace NsSquare {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // double buffer

template <typename DT_X>
class Square {
public:
    __aicore__ inline Square() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData)
    {
        // 多核切分：本核处理长度 = min(blockFactor, 总元素数 - blockFactor * blockIdx)
        uint32_t blockIdx = AscendC::GetBlockIdx();
        int64_t remainderLength =
            static_cast<int64_t>(tilingData->totalNum) - static_cast<int64_t>(tilingData->blockFactor) * blockIdx;
        this->blockLength = remainderLength > 0 ? static_cast<uint32_t>(remainderLength) : 0;
        if (this->blockLength > tilingData->blockFactor) {
            this->blockLength = tilingData->blockFactor;
        }
        this->tileLength = tilingData->ubFactor;
        if (this->tileLength == 0) {
            this->tileLength = 1;
        }
        this->tileNum = (this->blockLength + this->tileLength - 1) / this->tileLength;

        inputGMX.SetGlobalBuffer(
            (__gm__ DT_X*)x + static_cast<int64_t>(tilingData->blockFactor) * blockIdx, this->blockLength);
        outputGMY.SetGlobalBuffer(
            (__gm__ DT_X*)y + static_cast<int64_t>(tilingData->blockFactor) * blockIdx, this->blockLength);

        pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        if (this->blockLength == 0) {
            return;
        }
        for (uint32_t i = 0; i < this->tileNum; i++) {
            uint32_t offset = i * this->tileLength;
            uint32_t curLen = this->blockLength - offset;
            if (curLen > this->tileLength) {
                curLen = this->tileLength;
            }
            CopyIn(i, curLen);
            Compute(curLen);
            CopyOut(i, curLen);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t progress, uint32_t len)
    {
        LocalTensor<DT_X> xLocal = inputQueueX.template AllocTensor<DT_X>();
        // 非对齐/尾块统一使用 DataCopyPad，避免 32B 截断丢数据
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = len * sizeof(DT_X);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        DataCopyPad(xLocal, inputGMX[progress * this->tileLength], copyParams,
                    {false, 0, 0, static_cast<DT_X>(0)});
        inputQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<DT_X> xLocal = inputQueueX.template DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueueY.template AllocTensor<DT_X>();
        // y = x * x
        AscendC::Mul(yLocal, xLocal, xLocal, len);
        outputQueueY.template EnQue<DT_X>(yLocal);
        inputQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t progress, uint32_t len)
    {
        LocalTensor<DT_X> yLocal = outputQueueY.template DeQue<DT_X>();
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = len * sizeof(DT_X);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        DataCopyPad(outputGMY[progress * this->tileLength], yLocal, copyParams);
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueueX;
    TQue<QuePosition::VECOUT, 1> outputQueueY;
    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> outputGMY;
    uint32_t blockLength = 0;  // 当前核实际处理的元素数
    uint32_t tileNum = 0;      // 当前核内分块数
    uint32_t tileLength = 0;   // 满块元素数
};

} // namespace NsSquare
#endif // SQUARE_H
