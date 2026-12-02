#include "less_equal_tiling.h"
#include "../../../op_kernel/less_equal.cpp"
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include "tikicpulib.h"

TEST(LessEqualKernelTest, float_tail_values)
{
    constexpr size_t size = 1025;
    auto *x1 = static_cast<float *>(AscendC::GmAlloc(size * sizeof(float)));
    auto *x2 = static_cast<float *>(AscendC::GmAlloc(size * sizeof(float)));
    auto *y = static_cast<uint8_t *>(AscendC::GmAlloc(size));
    auto *workspace = static_cast<uint8_t *>(AscendC::GmAlloc(32));
    auto *raw = static_cast<uint8_t *>(AscendC::GmAlloc(sizeof(LessEqualTilingData)));
    ASSERT_NE(x1, nullptr); ASSERT_NE(x2, nullptr); ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr); ASSERT_NE(raw, nullptr);
    for (size_t i=0; i<size; ++i) {
        x1[i] = static_cast<float>(static_cast<int>(i%41)-20);
        x2[i] = static_cast<float>(static_cast<int>(i%37)-18);
        y[i] = 0x7f;
    }
    x1[0] = 0.0f; x2[0] = -0.0f;
    x1[1] = NAN; x2[1] = 1.0f;
    x1[2] = INFINITY; x2[2] = INFINITY;
    auto *data = reinterpret_cast<LessEqualTilingData *>(raw);
    data->totalNum=size; data->blockFactor=size; data->ubFactor=256;
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((less_equal<float>), 1, reinterpret_cast<uint8_t *>(x1), reinterpret_cast<uint8_t *>(x2), y, workspace, raw);
    for (size_t i=0; i<size; ++i) EXPECT_EQ(y[i], static_cast<uint8_t>(x1[i]<=x2[i])) << i;
    AscendC::GmFree(x1); AscendC::GmFree(x2); AscendC::GmFree(y);
    AscendC::GmFree(workspace); AscendC::GmFree(raw);
}
