/*!
 * \file test_gelu.cpp
 * \brief Gelu 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "gelu_tiling.h"
#include "../../../op_kernel/gelu.cpp"

#include <array>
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

static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static float HalfToFloat(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float v = ldexpf(static_cast<float>(mant), -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

static float GeluRef(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

class GeluKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "GeluKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "GeluKernelTest TearDown" << endl;
    }
};

TEST_F(GeluKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(GeluTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 4;
    std::vector<uint8_t> xHost(xByteSize);
    std::vector<uint8_t> yHost(yByteSize);
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);
    
    { std::ifstream f(root + "/input/x.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x), 65536); ASSERT_EQ(f.gcount(), 65536); }
    
    GeluTilingData* tilingData = reinterpret_cast<GeluTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((gelu<1>), numBlocks, x, y, workspace, tiling);
    
    // 将输出数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(GeluKernelTest, test_kernel_run_fp16)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(GeluTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = size * 2;
    constexpr size_t yByteSize = size * 2;
    std::vector<uint16_t> xHost(size);
    std::vector<uint16_t> yHost(size);
    for (size_t i = 0; i < size; ++i) {
        const float v = (static_cast<float>(i % 257) - 128.0f) * 0.046875f;
        xHost[i] = FloatToHalf(v);
    }

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    memcpy(x, xHost.data(), xByteSize);

    GeluTilingData* tilingData = reinterpret_cast<GeluTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF((gelu<0>), numBlocks, x, y, workspace, tiling);

    memcpy(yHost.data(), y, yByteSize);

    size_t mismatch = 0;
    float maxErr = 0.0f;
    size_t worstIdx = 0;
    for (size_t i = 0; i < size; ++i) {
        const float ref = GeluRef(HalfToFloat(xHost[i]));
        const float got = HalfToFloat(yHost[i]);
        const float err = fabsf(got - ref);
        if (err > maxErr) {
            maxErr = err;
            worstIdx = i;
        }
        if (err > 0.05f * (1.0f + fabsf(ref))) {
            ++mismatch;
        }
    }
    EXPECT_EQ(mismatch, 0u)
        << "fp16 gelu mismatch count=" << mismatch
        << ", worstIdx=" << worstIdx
        << ", x=" << HalfToFloat(xHost[worstIdx])
        << ", ref=" << GeluRef(HalfToFloat(xHost[worstIdx]))
        << ", got=" << HalfToFloat(yHost[worstIdx])
        << ", maxErr=" << maxErr;

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
