/*!
 * \file test_addcmul.cpp
 * \brief Addcmul 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "addcmul_tiling.h"
#include "../../../op_kernel/addcmul.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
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
    constexpr uint32_t numBlocks = 1;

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
    std::unique_ptr<uint8_t, decltype(&AscendC::GmFree)> inputOwner(
        static_cast<uint8_t*>(AscendC::GmAlloc(inputByteSize)), &AscendC::GmFree);
    uint8_t* input = inputOwner.get();
    ASSERT_NE(input, nullptr) << "GmAlloc failed: input";
    std::unique_ptr<uint8_t, decltype(&AscendC::GmFree)> x1Owner(
        static_cast<uint8_t*>(AscendC::GmAlloc(x1ByteSize)), &AscendC::GmFree);
    uint8_t* x1 = x1Owner.get();
    ASSERT_NE(x1, nullptr) << "GmAlloc failed: x1";
    std::unique_ptr<uint8_t, decltype(&AscendC::GmFree)> x2Owner(
        static_cast<uint8_t*>(AscendC::GmAlloc(x2ByteSize)), &AscendC::GmFree);
    uint8_t* x2 = x2Owner.get();
    ASSERT_NE(x2, nullptr) << "GmAlloc failed: x2";
    std::unique_ptr<uint8_t, decltype(&AscendC::GmFree)> yOwner(
        static_cast<uint8_t*>(AscendC::GmAlloc(yByteSize)), &AscendC::GmFree);
    uint8_t* y = yOwner.get();
    ASSERT_NE(y, nullptr) << "GmAlloc failed: y";
    std::unique_ptr<uint8_t, decltype(&AscendC::GmFree)> workspaceOwner(
        static_cast<uint8_t*>(AscendC::GmAlloc(32)), &AscendC::GmFree);
    uint8_t* workspace = workspaceOwner.get();
    ASSERT_NE(workspace, nullptr) << "GmAlloc failed: workspace";
    std::unique_ptr<uint8_t, decltype(&AscendC::GmFree)> tilingOwner(
        static_cast<uint8_t*>(AscendC::GmAlloc(tilingDataSize)), &AscendC::GmFree);
    uint8_t* tiling = tilingOwner.get();
    ASSERT_NE(tiling, nullptr) << "GmAlloc failed: tiling";
    
    { std::ifstream f(root + "/input/input.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(input), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/x1.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x1), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/x2.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x2), 65536); ASSERT_EQ(f.gcount(), 65536); }
    
    // Match samples/case.json (value=0.5) and initialize every tiling field.
    AddcmulTilingData* tilingData = reinterpret_cast<AddcmulTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = 1024;
    tilingData->value = 0.5f;
    
    // TODO: tilingKey 应与 op_host/addcmul_tiling.cpp 中 SetTilingKey 设置的值一致
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((addcmul<1>), numBlocks, input, x1, x2, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
}
