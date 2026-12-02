/*!
 * Copyright (c) 2026 AtomGit
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GCD123_H
#define GCD123_H

#include <cstdint>

#include "tpl_kernel.h"
#include "tpl_operator.h"
#include "kernel_tiling.h"
#include "kernel_operator.h"
#include "operator_api.h"
#include "operator/common/common_define.h"
#include "operator/ascendc/operator.h"

#include "gcd123_t.h"

using namespace opt;

extern "C" __global__ __aicore__ void gcd123(GM_ADDR gp_self, GM_ADDR gp_other, GM_ADDR gp_out,
                                             GM_ADDR gp_workspace, GM_ADDR gp_params)
{
    auto pipe = TPipe::GetPipe(gp_workspace, 0);
    GCD123TilingData *pTiling = GetTilingData<GCD123TilingData>(0, gp_params);
    Gcd123T op(*pTiling);

    AscendC::TQue<AscendC::QueProperty::WRITE> selfQue{"self", pipe, AscendC::TPipe::PIPE_A,
                                                       32 * 1024, gp_self, sizeof(uint16_t)};
    AscendC::TQue<AscendC::QueProperty::WRITE> otherQue{"other", pipe, AscendC::TPipe::PIPE_A,
                                                         32 * 1024, gp_other, sizeof(uint16_t)};
    AscendC::TQue<AscendC::QueProperty::WRITE> outQue{"out", pipe, AscendC::TPipe::PIPE_B,
                                                       32 * 1024, gp_out, sizeof(uint16_t)};

    op.Init(selfQue, otherQue, outQue, &pipe);
    while (true) {
        op.Cal();
        if (!selfQue.Done() || !otherQue.Done() || !outQue.Done()) {
            break;
        }
    }
}

#endif // GCD123_H
