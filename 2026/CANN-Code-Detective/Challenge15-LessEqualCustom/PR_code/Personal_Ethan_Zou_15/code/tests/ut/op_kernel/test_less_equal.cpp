/*!
 * \file test_less_equal.cpp
 * \brief LessEqual 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "less_equal_tiling.h"
#include "../../../op_kernel/less_equal.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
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

class LessEqualKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "LessEqualKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "LessEqualKernelTest TearDown" << endl;
    }
};

TEST_F(LessEqualKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(LessEqualTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t x1ByteSize = 16384 * 4;
    constexpr size_t x2ByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 1;
    std::vector<uint8_t> x1Host(x1ByteSize);
    std::vector<uint8_t> x2Host(x2ByteSize);
    std::vector<uint8_t> yHost(yByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    { std::ifstream f(root + "/input/x1.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x1), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/x2.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x2), 65536); ASSERT_EQ(f.gcount(), 65536); }
    
    // A bounded tile leaves room for input queues, bool output, mask and Select scratch.
    LessEqualTilingData* tilingData = reinterpret_cast<LessEqualTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = 1024;
    
    // float32 dispatch uses key 1.
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((::less_equal<1>), numBlocks, x1, x2, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Exercise byte-output tails and IEEE comparisons independently of sample files.
// Two dispatches are tested because the Compare input dtype changes mask packing.
template <typename T, uint32_t key>
static void CheckBoundaryCase(size_t size)
{
    constexpr size_t guardBytes = 32;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float values[] = {0.0f, -0.0f, 1.0f, -1.0f, inf, -inf, nan, 65504.0f,
        -65504.0f, 1.0009765625f, 1.00000011920928955078125f, 0.00006103515625f};
    std::vector<T> lhs(size), rhs(size);
    for (size_t i = 0; i < size; ++i) {
        lhs[i] = static_cast<T>(values[(i / 12) % 12]);
        rhs[i] = static_cast<T>(values[i % 12]);
    }
    auto* x1 = static_cast<uint8_t*>(AscendC::GmAlloc(size * sizeof(T)));
    auto* x2 = static_cast<uint8_t*>(AscendC::GmAlloc(size * sizeof(T)));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(size + guardBytes));
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(LessEqualTilingData)));
    ASSERT_NE(x1, nullptr);
    ASSERT_NE(x2, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);
    std::memcpy(x1, lhs.data(), size * sizeof(T));
    std::memcpy(x2, rhs.data(), size * sizeof(T));
    std::memset(y, 0xcc, size + guardBytes);
    LessEqualTilingData data;
    data.totalNum = static_cast<int64_t>(size);
    data.blockFactor = 512;
    data.ubFactor = 256;
    std::memcpy(tiling, &data, sizeof(data));
    const uint32_t numBlocks = static_cast<uint32_t>((size + 511) / 512);
    ICPU_SET_TILING_KEY(key);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((::less_equal<key>), numBlocks, x1, x2, y, workspace, tiling);
    for (size_t i = 0; i < size; ++i) {
        EXPECT_EQ(y[i], static_cast<uint8_t>(static_cast<float>(lhs[i]) <= static_cast<float>(rhs[i])))
            << "size=" << size << ", index=" << i;
    }
    for (size_t i = size; i < size + guardBytes; ++i) {
        EXPECT_EQ(y[i], 0xcc) << "output guard overwritten at " << i;
    }
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(LessEqualKernelTest, float32_byte_tails_and_special_values)
{
    for (size_t size : {1, 31, 33, 127, 129, 255, 257, 513, 1025, 16385}) {
        CheckBoundaryCase<float, 1>(size);
    }
}

TEST_F(LessEqualKernelTest, float16_byte_tails_and_special_values)
{
    for (size_t size : {1, 31, 33, 127, 129, 255, 257, 513, 1025, 16385}) {
        CheckBoundaryCase<half, 0>(size);
    }
}
