// ---------------------------------------------------------------------------
// atanh_ascendc.h
//
// Element-wise atanh math for the AscendC kernel.
//
//   atanh(x) = 0.5 * ln((1 + x) / (1 - x))
//            = 0.5 * (ln(1 + x) - ln(1 - x))        <- form implemented
//
// The subtracted-log form avoids an explicit vector division and is more
// numerically stable in float16 when |x| is close to 1 (the intermediate
// ratio (1+x)/(1-x) would overflow/underflow far earlier than the two logs).
//
// Domain: x in (-1, 1). For x = +1 / -1 the mathematically correct results
// are +inf / -inf; for |x| > 1 they are NaN. The vector ln() instruction
// produces exactly that behaviour for non-positive arguments, so no special
// casing is needed.
// ---------------------------------------------------------------------------
#ifndef ATANH_ASCENDC_H
#define ATANH_ASCENDC_H

#include "kernel_operator.h"
#include "vector_tube.h"
#include "vector_tensor.h"

using AscendC::half;
using AscendC::LocalTensor;

// Computes outLocal = atanh(xLocal) element-wise over `len` float16 elements.
//
// All tensors must be UB tensors allocated for at least `len` elements.
// xLocal and outLocal must be distinct; plusOne / minusOne / lnPlus /
// lnMinus / diff are scratch buffers, all distinct from each other.
__aicore__ inline void AtanhComputeBlock(const LocalTensor<half> &xLocal,
                                         const LocalTensor<half> &plusOne,
                                         const LocalTensor<half> &minusOne,
                                         const LocalTensor<half> &lnPlus,
                                         const LocalTensor<half> &lnMinus,
                                         const LocalTensor<half> &diff,
                                         LocalTensor<half> &outLocal,
                                         uint32_t len) {
    using AscendC::Adds;
    using AscendC::Subs;
    using AscendC::Neg;
    using AscendC::Ln;
    using AscendC::Sub;
    using AscendC::Muls;

    const half kOne = static_cast<half>(1.0f);
    const half kHalf = static_cast<half>(0.5f);

    Adds(plusOne, xLocal, kOne, len);    // plusOne  = x + 1
    Subs(minusOne, xLocal, kOne, len);   // minusOne = x - 1
    Neg(minusOne, minusOne, len);        // minusOne = 1 - x
    Ln(lnPlus, plusOne, len);            // lnPlus   = ln(1 + x)
    Ln(lnMinus, minusOne, len);          // lnMinus  = ln(1 - x)
    Sub(diff, lnPlus, lnMinus, len);     // diff     = ln(1+x) - ln(1-x)
    Muls(outLocal, diff, kHalf, len);    // outLocal = 0.5 * diff
}

#endif  // ATANH_ASCENDC_H
