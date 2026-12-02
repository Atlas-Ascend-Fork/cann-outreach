/*!
 * \file test_leakyrelu.cpp
 * \brief kernel UT：构造 tilingData 直接跑 kernel，逐元素校验含负半轴/零/边界
 */
#include "leakyrelu_tiling.h"
#include "../../../op_kernel/leakyrelu.cpp"
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

class LeakyreluKernelTest : public testing::Test {};

static float Golden(float x, float a) { return (x > 0.0f) ? x : (a * x); }

TEST_F(LeakyreluKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(LeakyreluTilingData);
    constexpr uint32_t numBlocks = 1;
    constexpr size_t byteSize = size * sizeof(float);
    constexpr float alpha = 0.01f;

    std::vector<float> xHost(size);
    // 非平凡数据：正、负、零、正负零、大小量级交替，保证对负半轴有鉴别力
    for (size_t i = 0; i < size; ++i) {
        switch (i % 8) {
            case 0: xHost[i] =  3.0f;  break;
            case 1: xHost[i] = -3.0f;  break;
            case 2: xHost[i] =  0.0f;  break;
            case 3: xHost[i] = -0.0f;  break;
            case 4: xHost[i] =  1e-4f; break;
            case 5: xHost[i] = -1e4f;  break;
            case 6: xHost[i] =  10.0f; break;
            default:xHost[i] = -10.0f; break;
        }
    }
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    memset(tiling, 0, tilingDataSize);
    memcpy(x, xHost.data(), byteSize);

    LeakyreluTilingData* td = reinterpret_cast<LeakyreluTilingData*>(tiling);
    td->totalLength = static_cast<uint32_t>(size);
    td->tileNum = 8;
    td->negativeSlope = alpha;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((leakyrelu<float>), numBlocks, x, y, workspace, tiling);

    std::vector<float> yHost(size, 0.0f);
    memcpy(yHost.data(), y, byteSize);
    float maxAbs = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        const float ref = Golden(xHost[i], alpha);
        const float d = std::fabs(yHost[i] - ref);
        if (d > maxAbs) { maxAbs = d; }
    }
    EXPECT_LT(maxAbs, 1.0e-3f) << "LeakyReLU kernel max_abs_diff=" << maxAbs;

    // 供 sample.py 比对（若设置 SAMPLE_DIR）
    const char* root = std::getenv("SAMPLE_DIR");
    if (root) {
        std::ofstream ofs(std::string(root) + "/output/y.bin", std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(yHost.data()), byteSize);
    }
    AscendC::GmFree(x); AscendC::GmFree(y);
    AscendC::GmFree(workspace); AscendC::GmFree(tiling);
}
