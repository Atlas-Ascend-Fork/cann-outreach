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
#include <memory>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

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
    std::vector<uint8_t> yHost(yByteSize);

    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    const auto release = [](uint8_t* ptr) { AscendC::GmFree(ptr); };
    const auto allocate = [release](size_t bytes) {
        return std::unique_ptr<uint8_t, decltype(release)>(
            static_cast<uint8_t*>(AscendC::GmAlloc(bytes)), release);
    };
    auto x1Owner = allocate(x1ByteSize);
    auto* x1 = x1Owner.get();
    ASSERT_NE(x1, nullptr) << "GmAlloc failed: x1";
    auto x2Owner = allocate(x2ByteSize);
    auto* x2 = x2Owner.get();
    ASSERT_NE(x2, nullptr) << "GmAlloc failed: x2";
    auto yOwner = allocate(yByteSize);
    auto* y = yOwner.get();
    ASSERT_NE(y, nullptr) << "GmAlloc failed: y";
    auto workspaceOwner = allocate(32);
    auto* workspace = workspaceOwner.get();
    ASSERT_NE(workspace, nullptr) << "GmAlloc failed: workspace";
    auto tilingOwner = allocate(tilingDataSize);
    auto* tiling = tilingOwner.get();
    ASSERT_NE(tiling, nullptr) << "GmAlloc failed: tiling";

    { std::ifstream f(root + "/input/x1.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x1), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/x2.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x2), 65536); ASSERT_EQ(f.gcount(), 65536); }

    LessEqualTilingData* tilingData = reinterpret_cast<LessEqualTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = 1024;

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF((less_equal<1>), numBlocks, x1, x2, y, workspace, tiling);

    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }

}
