/*!
 * \file test_clip_by_value.cpp
 * \brief ClipByValue 算子 kernel UT 测试（p00287621）
 *
 * 独立运行：直接构造 tilingData（字段与 op_kernel/clip_by_value_tiling_data.h
 * 一致），tilingKey=1 对应 float32 实例，读取 samples 输入，输出 y.bin 供比对。
 */

#include "clip_by_value_tiling.h"
#include "../../../op_kernel/clip_by_value.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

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
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = 16384 * 4;
    constexpr size_t mnByteSize = 16384 * 4;
    constexpr size_t mxByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 4;
    std::vector<uint8_t> xHost(xByteSize);
    std::vector<uint8_t> mnHost(mnByteSize);
    std::vector<uint8_t> mxHost(mxByteSize);
    std::vector<uint8_t> yHost(yByteSize);

    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* clip_value_min = (uint8_t*)AscendC::GmAlloc(mnByteSize);
    uint8_t* clip_value_max = (uint8_t*)AscendC::GmAlloc(mxByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    { std::ifstream f(root + "/input/x.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/clip_value_min.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(clip_value_min), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/clip_value_max.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(clip_value_max), 65536); ASSERT_EQ(f.gcount(), 65536); }

    // 单核整块：totalLength = blockLength = tileLength = 16384，
    // 与 op_host/clip_by_value_tiling.cpp 在 (8,2048) fp32 下的切分同源
    ClipByValueTilingData* tilingData = reinterpret_cast<ClipByValueTilingData*>(tiling);
    tilingData->totalLength = size;
    tilingData->blockLength = size;
    tilingData->tileLength = size;

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF((clip_by_value<1>), numBlocks, x, clip_value_min, clip_value_max, y, workspace, tiling);

    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }

    AscendC::GmFree(x);
    AscendC::GmFree(clip_value_min);
    AscendC::GmFree(clip_value_max);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
