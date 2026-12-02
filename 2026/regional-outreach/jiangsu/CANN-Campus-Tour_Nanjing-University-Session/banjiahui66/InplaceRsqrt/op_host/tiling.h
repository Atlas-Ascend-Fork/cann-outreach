/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * InplaceRsqrt operator - shared tiling definition.
 *
 * This header is the SINGLE SOURCE OF TRUTH for the tiling layout. It is
 * included by BOTH the host tiling code (op_host/op_host.cpp) and the
 * device kernel (op_kernel/inplace_rsqrt.cpp).  Keep the field order and
 * types identical on both sides - the struct is memcpy'd verbatim from the
 * host into the kernel's tiling buffer, so any layout mismatch silently
 * corrupts the data.
 */
#ifndef INPLACE_RSQRT_TILING_H
#define INPLACE_RSQRT_TILING_H

#include <cstdint>

// ---------------------------------------------------------------------------
// Vector block length (in half elements).
// 1024 half = 2048 bytes per UB buffer. Must be a multiple of the FP16 vector
// width (128 half per 256-byte vector line).  Change here AND in the kernel
// if you tune it; the host copies this value into the tiling so the kernel
// always uses whatever the host programmed.
// ---------------------------------------------------------------------------
#define RSQRT_BLOCK_LEN 1024

// ---------------------------------------------------------------------------
// Tiling struct shared between host and device.
// Layout is deliberately naturally aligned (no internal padding):
//   [ int64 totalElements ][ int64 blockLen ][ int32 blockDim ][ int32 reserved ]
//   = 8 + 8 + 4 + 4 = 24 bytes on both x86/x64 host and the Ascend device.
// ---------------------------------------------------------------------------
struct TilingInplaceRsqrt {
    int64_t totalElements;  // total element count of the input tensor (N4*N3*N2*N1)
    int64_t blockLen;       // vector block length in half elements (RSQRT_BLOCK_LEN)
    int32_t blockDim;       // number of AI cores (blocks) the tensor is split across
    int32_t reserved;       // alignment pad, keep zero
};

#endif  // INPLACE_RSQRT_TILING_H
