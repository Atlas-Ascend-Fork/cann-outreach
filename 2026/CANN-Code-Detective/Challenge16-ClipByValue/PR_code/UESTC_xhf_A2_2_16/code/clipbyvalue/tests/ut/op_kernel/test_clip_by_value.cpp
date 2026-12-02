/*!
 * \file test_clip_by_value.cpp
 * \brief ClipByValue 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "clip_by_value_tiling.h"
#include "../../../op_kernel/clip_by_value.cpp"

#include <algorithm>
#include <memory>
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

class ClipByValueKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "ClipByValueKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "ClipByValueKernelTest TearDown" << endl;
    }
};

TEST_F(ClipByValueKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(ClipByValueTilingData);
    constexpr uint32_t numBlocks = 16;

    constexpr size_t xByteSize = 16384 * 4;
    constexpr size_t clip_value_minByteSize = 16384 * 4;
    constexpr size_t clip_value_maxByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 4;
    std::vector<uint8_t> xHost(xByteSize);
    std::vector<uint8_t> clip_value_minHost(clip_value_minByteSize);
    std::vector<uint8_t> clip_value_maxHost(clip_value_maxByteSize);
    std::vector<uint8_t> yHost(yByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* clip_value_min = (uint8_t*)AscendC::GmAlloc(clip_value_minByteSize);
    uint8_t* clip_value_max = (uint8_t*)AscendC::GmAlloc(clip_value_maxByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    { std::ifstream f(root + "/input/x.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/clip_value_min.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(clip_value_min), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/clip_value_max.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(clip_value_max), 65536); ASSERT_EQ(f.gcount(), 65536); }
    
    ASSERT_NE(tiling, nullptr);
    std::memset(tiling, 0, tilingDataSize);
    ClipByValueTilingData* tilingData = reinterpret_cast<ClipByValueTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size / numBlocks;
    tilingData->ubFactor = 512;
    
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((clip_by_value<1>), numBlocks, x, clip_value_min, clip_value_max, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
    AscendC::GmFree(x);
    AscendC::GmFree(clip_value_min);
    AscendC::GmFree(clip_value_max);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(ClipByValueKernelTest, handles_multicore_unaligned_tail)
{
    constexpr int64_t total = 1031;
    constexpr int64_t block = 520;
    constexpr int64_t tile = 512;
    constexpr uint32_t cores = 2;
    constexpr int64_t guard = 8;
    constexpr float sentinel = -77.0f;
    constexpr size_t bytes = total * sizeof(float);

    const auto freeGm = [](uint8_t* ptr) { AscendC::GmFree(ptr); };
    const auto allocate = [freeGm](size_t size) {
        return std::unique_ptr<uint8_t, decltype(freeGm)>(
            static_cast<uint8_t*>(AscendC::GmAlloc(size)), freeGm);
    };
    auto input = allocate(bytes);
    auto lower = allocate(bytes);
    auto upper = allocate(bytes);
    auto output = allocate((total + guard) * sizeof(float));
    auto workspace = allocate(32);
    auto tiling = allocate(sizeof(ClipByValueTilingData));
    ASSERT_TRUE(input && lower && upper && output && workspace && tiling);

    auto* x = reinterpret_cast<float*>(input.get());
    auto* minValue = reinterpret_cast<float*>(lower.get());
    auto* maxValue = reinterpret_cast<float*>(upper.get());
    auto* y = reinterpret_cast<float*>(output.get());
    for (int64_t i = 0; i < total; ++i) {
        x[i] = static_cast<float>(i % 11 - 5);
        minValue[i] = static_cast<float>(i % 3 - 2);
        maxValue[i] = static_cast<float>(i % 5 - 1);
    }
    std::fill_n(y, total + guard, sentinel);

    const ClipByValueTilingData data{total, block, tile};
    std::memcpy(tiling.get(), &data, sizeof(data));
    auto* inputAddr = input.get();
    auto* lowerAddr = lower.get();
    auto* upperAddr = upper.get();
    auto* outputAddr = output.get();
    auto* workspaceAddr = workspace.get();
    auto* tilingAddr = tiling.get();
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((clip_by_value<1>), cores, inputAddr, lowerAddr, upperAddr, outputAddr, workspaceAddr, tilingAddr);

    for (int64_t i = 0; i < total; ++i) {
        EXPECT_FLOAT_EQ(y[i], std::max(std::min(x[i], maxValue[i]), minValue[i])) << "at element " << i;
    }
    for (int64_t i = total; i < total + guard; ++i) {
        EXPECT_FLOAT_EQ(y[i], sentinel) << "output guard at element " << i;
    }
}
