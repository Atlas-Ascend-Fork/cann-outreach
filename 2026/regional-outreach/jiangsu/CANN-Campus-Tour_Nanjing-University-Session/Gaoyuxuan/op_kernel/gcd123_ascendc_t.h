/*!
 * Copyright (c) 2026 AtomGit
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GCD123_ASCENDC_T_H
#define GCD123_ASCENDC_T_H

#include <cstdint>
#include <algorithm>

#include "kernel_operator.h"
#include "tpl_operator.h"
#include "operator_api.h"
#include "operator/common/common_define.h"
#include "operator/ascendc/operator.h"

namespace opt {
constexpr int32_t GCD_MAX_DIM = 4;
constexpr int32_t GCD_BLOCK = 32;
constexpr int32_t GCD_MAX_ITERATIONS = 60;
constexpr int32_t GCD_MAX_VALUE = 1023;

struct GCD123TilingData {
    int32_t selfShape[GCD_MAX_DIM];
    int32_t otherShape[GCD_MAX_DIM];
    int32_t outShape[GCD_MAX_DIM];
};

__aicore__ inline int32_t GcdAbsInt(int32_t value)
{
    return (value < 0) ? -value : value;
}

__aicore__ inline int32_t GcdInt(int32_t a, int32_t b)
{
    a = GcdAbsInt(a);
    b = GcdAbsInt(b);
    if (a > GCD_MAX_VALUE) {
        a = GCD_MAX_VALUE;
    }
    if (b > GCD_MAX_VALUE) {
        b = GCD_MAX_VALUE;
    }
    for (int32_t i = 0; i < GCD_MAX_ITERATIONS; ++i) {
        if (b == 0) {
            break;
        }
        int32_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

__aicore__ inline int32_t GcdShapeCount(const int32_t *shape)
{
    return shape[0] * shape[1] * shape[2] * shape[3];
}

__aicore__ inline int32_t GcdInputPos(int32_t outFlat, const int32_t *outShape,
                                      const int32_t *inShape)
{
    // 输出 4D 坐标 outPos 经 inPos = (inDim==1 || inDim==0) ? 0 : outPos 映射后，
    // 按输入 shape 自身 stride（占位维度 inShape[K]==1 仍参与累乘，贡献为 0）重组
    // 出输入 flat 下标。非占位维度 inDim>1 时 broadcast 约定 inDim==outDim，
    // 故 inPos==outPos；同 shape 场景 inStride==outStride，映射为恒等；
    // 占位维度 inPos==0，贡献为 0。下标保证 < GcdShapeCount(inShape)。
    int32_t idx = 0;
    for (int32_t dim = GCD_MAX_DIM - 1; dim >= 0; --dim) {
        int32_t outStride = 1;
        int32_t inStride = 1;
        for (int32_t k = dim + 1; k < GCD_MAX_DIM; ++k) {
            outStride *= outShape[k];
            inStride *= inShape[k];
        }
        const int32_t outDim = outShape[dim];
        const int32_t inDim = inShape[dim];
        const int32_t outPos = (outDim == 0) ? 0 : (outFlat / outStride) % outDim;
        const int32_t inPos = (inDim == 1 || inDim == 0) ? 0 : outPos;
        idx += inPos * inStride;
    }
    return idx;
}

class GcdAscendc {
public:
    __aicore__ explicit GcdAscendc(const GCD123TilingData &gParams)
    {
        for (int32_t i = 0; i < GCD_MAX_DIM; ++i) {
            this->selfShape_[i] = gParams.selfShape[i];
            this->otherShape_[i] = gParams.otherShape[i];
            this->outShape_[i] = gParams.outShape[i];
        }
        this->outCursor_ = 0;
        this->take_ = 0;
    }

    __aicore__ void Init(AscendC::TPipe *pipe)
    {
        this->pipe_ = pipe;
    }

    __aicore__ bool Prepare(AscendC::TQue<AscendC::QueProperty::WRITE> &self,
                            AscendC::TQue<AscendC::QueProperty::WRITE> &other,
                            AscendC::TQue<AscendC::QueProperty::WRITE> &out)
    {
        const int32_t remaining = this->RemainingOut();
        if (remaining == 0) {
            return false;
        }
        this->take_ = std::min<int32_t>(remaining, GCD_BLOCK);

        const int32_t selfCount = GcdShapeCount(this->selfShape_);
        const int32_t otherCount = GcdShapeCount(this->otherShape_);
        const int32_t takeSelf = std::min<int32_t>(this->take_, selfCount);
        const int32_t takeOther = std::min<int32_t>(this->take_, otherCount);

        self.BlockDim(takeSelf, 1);
        other.BlockDim(takeOther, 1);
        out.BlockDim(this->take_, 1);
        if (!self.Block() || !other.Block() || !out.Block()) {
            return false;
        }
        return self.Commit() && other.Commit() && out.Commit();
    }

    __aicore__ void Cal(AscendC::TQue<AscendC::QueProperty::WRITE> &self,
                        AscendC::TQue<AscendC::QueProperty::WRITE> &other,
                        AscendC::TQue<AscendC::QueProperty::WRITE> &out)
    {
        if (!this->Prepare(self, other, out)) {
            return;
        }

        AscendC::Tensor<AscendC::TensorAttr::VECTOR> selfBlock;
        AscendC::Tensor<AscendC::TensorAttr::VECTOR> otherBlock;
        AscendC::Tensor<AscendC::TensorAttr::VECTOR> outBlock;
        self.GetBlock(selfBlock);
        other.GetBlock(otherBlock);
        out.GetBlock(outBlock);

        const int32_t selfCount = GcdShapeCount(this->selfShape_);
        const int32_t otherCount = GcdShapeCount(this->otherShape_);
        for (int32_t i = 0; i < this->take_; ++i) {
            const int32_t outFlat = this->outCursor_ + i;
            int32_t selfFlat = GcdInputPos(outFlat, this->outShape_, this->selfShape_);
            int32_t otherFlat = GcdInputPos(outFlat, this->outShape_, this->otherShape_);
            if (selfCount > 0 && selfFlat >= selfCount) {
                selfFlat = selfCount - 1;
            }
            if (otherCount > 0 && otherFlat >= otherCount) {
                otherFlat = otherCount - 1;
            }
            const int32_t selfVal = static_cast<int32_t>(selfBlock.GetValue(selfFlat));
            const int32_t otherVal = static_cast<int32_t>(otherBlock.GetValue(otherFlat));
            outBlock.SetValue(i, static_cast<uint16_t>(GcdInt(selfVal, otherVal)));
        }

        out.SetBlockData(outBlock, this->take_);
        self.Commit();
        other.Commit();
        out.Commit();
        this->outCursor_ += this->take_;
    }

private:
    __aicore__ inline int32_t RemainingOut() const
    {
        const int32_t outCount = GcdShapeCount(this->outShape_);
        return std::max<int32_t>(0, outCount - this->outCursor_);
    }

    AscendC::TPipe *pipe_ = nullptr;
    int32_t selfShape_[GCD_MAX_DIM] = {1, 1, 1, 1};
    int32_t otherShape_[GCD_MAX_DIM] = {1, 1, 1, 1};
    int32_t outShape_[GCD_MAX_DIM] = {1, 1, 1, 1};

    int32_t outCursor_ = 0;
    int32_t take_ = 0;
};
} // namespace opt

#endif // GCD123_ASCENDC_T_H
