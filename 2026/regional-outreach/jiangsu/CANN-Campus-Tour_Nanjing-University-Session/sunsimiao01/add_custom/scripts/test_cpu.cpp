/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-Open-Software-License-2.0
 *
 * CPU-debug verification harness for add_custom (tikicpulib, no NPU needed).
 * Allocates GM buffers, fills x / y, launches the kernel on simulated AI Cores
 * and checks z == x + y element-wise.
 */
#include "tikicpulib.h"

#include <cmath>
#include <cstdio>
#include <cstring>

#include "add_custom_tiling.h"

extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                                 __gm__ uint8_t *z, __gm__ uint8_t *workspace,
                                                 __gm__ uint8_t *tiling);

int main()
{
    constexpr uint32_t N2 = 8;
    constexpr uint32_t N1 = 2048;
    constexpr uint32_t totalLength = N2 * N1;
    constexpr uint32_t blockDim = 8;
    constexpr uint32_t tileNum = 8;
    const size_t bytes = totalLength * sizeof(half);

    auto xGm = (__gm__ uint8_t *)AscendC::GmAlloc(bytes);
    auto yGm = (__gm__ uint8_t *)AscendC::GmAlloc(bytes);
    auto zGm = (__gm__ uint8_t *)AscendC::GmAlloc(bytes);
    auto wsGm = (__gm__ uint8_t *)AscendC::GmAlloc(256);
    auto tilingGm = (__gm__ uint8_t *)AscendC::GmAlloc(sizeof(AddCustomTilingData));

    auto x = (half *)xGm;
    auto y = (half *)yGm;
    for (uint32_t i = 0; i < totalLength; i++) {
        x[i] = static_cast<float>(i % 100) * 0.5f;
        y[i] = static_cast<float>(i % 7) * 0.25f;
    }
    std::memset(zGm, 0, bytes);

    AddCustomTilingData tilingData{totalLength, tileNum};
    std::memcpy(tilingGm, &tilingData, sizeof(tilingData));

    ICPU_RUN_KF(add_custom, blockDim, xGm, yGm, zGm, wsGm, tilingGm);

    auto z = (half *)zGm;
    uint32_t errors = 0;
    for (uint32_t i = 0; i < totalLength; i++) {
        float expected = static_cast<float>(x[i]) + static_cast<float>(y[i]);
        float got = static_cast<float>(z[i]);
        if (std::fabs(expected - got) > 1e-2f) {
            if (errors < 5) {
                std::printf("Mismatch at %u: expected %f got %f\n", i, expected, got);
            }
            errors++;
        }
    }

    AscendC::GmFree(xGm);
    AscendC::GmFree(yGm);
    AscendC::GmFree(zGm);
    AscendC::GmFree(wsGm);
    AscendC::GmFree(tilingGm);

    if (errors == 0) {
        std::printf("PASS: add_custom CPU test, %u elements verified\n", totalLength);
        return 0;
    }
    std::printf("FAIL: %u mismatches\n", errors);
    return 1;
}