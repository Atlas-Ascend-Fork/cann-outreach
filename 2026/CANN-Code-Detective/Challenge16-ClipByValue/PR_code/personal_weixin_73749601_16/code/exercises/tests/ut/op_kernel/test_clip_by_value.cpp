/*!
 * \file test_clip_by_value.cpp
 * \brief ClipByValue 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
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
    constexpr size_t minByteSize = 16384 * 4;
    constexpr size_t maxByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 4;
    std::vector<uint8_t> xHost(xByteSize);
    std::vector<uint8_t> minHost(minByteSize);
    std::vector<uint8_t> maxHost(maxByteSize);
    std::vector<uint8_t> yHost(yByteSize);

    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* clip_value_min = (uint8_t*)AscendC::GmAlloc(minByteSize);
    uint8_t* clip_value_max = (uint8_t*)AscendC::GmAlloc(maxByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    { std::ifstream f(root + "/input/x.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/clip_value_min.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(clip_value_min), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/clip_value_max.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(clip_value_max), 65536); ASSERT_EQ(f.gcount(), 65536); }

    // tilingData 字段与 op_kernel/clip_by_value_tiling_data.h 的定义保持一致，
    // 赋值参考 op_host/clip_by_value_tiling.cpp 中的 tiling 计算逻辑
    ClipByValueTilingData* tilingData = reinterpret_cast<ClipByValueTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = 512;       // 256 的倍数，满足逐元素计算分块对齐粒度
    tilingData->minIsScalar = 0;      // 与输入形状一致的张量边界
    tilingData->maxIsScalar = 0;

    // tilingKey 与 op_host/clip_by_value_tiling.cpp 中 ASCENDC_TPL_SEL_PARAM 选择的实例对应
    // （DT_X datatype 模式下按 dtype 实例化；ICPU 调试用 1 表示 float 实例）
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF((clip_by_value<float>), numBlocks, x, clip_value_min, clip_value_max, y, workspace, tiling);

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
