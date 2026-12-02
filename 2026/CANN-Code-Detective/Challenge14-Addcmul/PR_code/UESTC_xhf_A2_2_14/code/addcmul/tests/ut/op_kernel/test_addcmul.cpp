/*!
 * \file test_addcmul.cpp
 * \brief Addcmul 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "addcmul_tiling.h"
#include "../../../op_kernel/addcmul.cpp"

#include <array>
#include <cmath>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

class AddcmulKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "AddcmulKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "AddcmulKernelTest TearDown" << endl;
    }
};

TEST_F(AddcmulKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(AddcmulTilingData);
    constexpr uint32_t numBlocks = 16;

    constexpr size_t inputByteSize = 16384 * 4;
    constexpr size_t x1ByteSize = 16384 * 4;
    constexpr size_t x2ByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 4;
    std::vector<uint8_t> inputHost(inputByteSize);
    std::vector<uint8_t> x1Host(x1ByteSize);
    std::vector<uint8_t> x2Host(x2ByteSize);
    std::vector<uint8_t> yHost(yByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    { std::ifstream f(root + "/input/input.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(input), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/x1.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x1), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/x2.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x2), 65536); ASSERT_EQ(f.gcount(), 65536); }
    
    AddcmulTilingData* tilingData = reinterpret_cast<AddcmulTilingData*>(tiling);
    *tilingData = AddcmulTilingData{};
    tilingData->totalNum = size;
    tilingData->blockFactor = 1024;
    tilingData->ubFactor = 256;
    tilingData->value = 0.5f;
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((addcmul<1>), numBlocks, input, x1, x2, y, workspace, tiling);
    
    const auto* a = reinterpret_cast<const float*>(input);
    const auto* b = reinterpret_cast<const float*>(x1);
    const auto* c = reinterpret_cast<const float*>(x2);
    const auto* result = reinterpret_cast<const float*>(y);
    for (size_t i = 0; i < size; ++i) {
        const double expected = static_cast<double>(a[i]) + 0.5 * b[i] * c[i];
        EXPECT_NEAR(result[i], expected, 1e-4 + 1e-4 * std::abs(expected)) << i;
    }

    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
    AscendC::GmFree(input);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}


template <typename T, uint32_t Key>
static void CheckGenerated(int64_t count, int64_t blockFactor, float value)
{
    constexpr int64_t guard = 16;
    const size_t bytes = (count + guard) * sizeof(T);
    auto* input = static_cast<T*>(AscendC::GmAlloc(bytes));
    auto* x1 = static_cast<T*>(AscendC::GmAlloc(bytes));
    auto* x2 = static_cast<T*>(AscendC::GmAlloc(bytes));
    auto* y = static_cast<T*>(AscendC::GmAlloc(bytes));
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(AddcmulTilingData)));
    for (int64_t i = 0; i < count + guard; ++i) {
        input[i] = static_cast<T>((i % 17 - 8) * 0.25f);
        x1[i] = static_cast<T>((i % 11 - 5) * 0.5f);
        x2[i] = static_cast<T>((i % 7 - 3) * 0.25f);
        y[i] = static_cast<T>(123.0f);
    }
    AddcmulTilingData data{count, blockFactor, 256, value};
    std::memcpy(tiling, &data, sizeof(data));
    ICPU_SET_TILING_KEY(Key);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    const uint32_t blocks = (count + blockFactor - 1) / blockFactor;
    ICPU_RUN_KF((addcmul<Key>), blocks,
                reinterpret_cast<uint8_t*>(input), reinterpret_cast<uint8_t*>(x1),
                reinterpret_cast<uint8_t*>(x2), reinterpret_cast<uint8_t*>(y), workspace, tiling);
    for (int64_t i = 0; i < count; ++i) {
        const double expected = static_cast<float>(input[i]) + static_cast<double>(value)
            * static_cast<float>(x1[i]) * static_cast<float>(x2[i]);
        EXPECT_FLOAT_EQ(static_cast<float>(y[i]), static_cast<float>(static_cast<T>(expected))) << i;
    }
    for (int64_t i = count; i < count + guard; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(y[i]), 123.0f) << "tail overwrite at " << i;
    }
    AscendC::GmFree(input);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(AddcmulKernelTest, FloatTailNegativeScale) { CheckGenerated<float, 1>(1031, 520, -0.125f); }
TEST_F(AddcmulKernelTest, HalfTailNegativeScale) { CheckGenerated<half, 0>(1031, 528, -0.125f); }
TEST_F(AddcmulKernelTest, HalfAligned) { CheckGenerated<half, 0>(16384, 1024, 0.5f); }
TEST_F(AddcmulKernelTest, ZeroScale) { CheckGenerated<float, 1>(16384, 1024, 0.0f); }
