/*!
 * Copyright (c) 2026 AtomGit
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GCD123_T_H
#define GCD123_T_H

#include "kernel_operator.h"
#include "tpl_kernel.h"
#include "tpl_operator.h"
#include "operator_api.h"
#include "operator/common/common_define.h"
#include "operator/ascendc/operator.h"

#include "gcd123_ascendc_t.h"

namespace opt {
class Gcd123T {
public:
    __aicore__ explicit Gcd123T(const GCD123TilingData &gParams)
    {
        this->op_ = GcdAscendc(gParams);
    }

    __aicore__ void Init(AscendC::TQue<AscendC::QueProperty::WRITE> &self,
                         AscendC::TQue<AscendC::QueProperty::WRITE> &other,
                         AscendC::TQue<AscendC::QueProperty::WRITE> &out,
                         AscendC::TPipe *pipe)
    {
        this->op_.Init(pipe);
        this->selfQue_ = &self;
        this->otherQue_ = &other;
        this->outQue_ = &out;
    }

    __aicore__ void Cal()
    {
        this->op_.Cal(*this->selfQue_, *this->otherQue_, *this->outQue_);
    }

private:
    GcdAscendc op_;
    AscendC::TQue<AscendC::QueProperty::WRITE> *selfQue_ = nullptr;
    AscendC::TQue<AscendC::QueProperty::WRITE> *otherQue_ = nullptr;
    AscendC::TQue<AscendC::QueProperty::WRITE> *outQue_ = nullptr;
};
} // namespace opt

#endif // GCD123_T_H
