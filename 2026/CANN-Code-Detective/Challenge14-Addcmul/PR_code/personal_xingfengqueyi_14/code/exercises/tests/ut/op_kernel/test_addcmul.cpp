/*!
 * \file test_addcmul.cpp
 * \brief Addcmul 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT。
 * 输入数据由 samples/sample.py 生成（SAMPLE_DIR/input/{input,x1,x2}.bin），
 * 输出写入 SAMPLE_DIR/output/y.bin，由 samples/sample.py verify 与 golden 比对。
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
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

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

    constexpr size_t inputByteSize = size * sizeof(float);
    constexpr size_t x1ByteSize = size * sizeof(float);
    constexpr size_t x2ByteSize = size * sizeof(float);
    constexpr size_t yByteSize = size * sizeof(float);

    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    {
        std::ifstream f(root + "/input/input.bin", std::ios::binary);
        ASSERT_TRUE(f.good());
        f.read(reinterpret_cast<char*>(input), inputByteSize);
        ASSERT_EQ(f.gcount(), inputByteSize);
    }
    {
        std::ifstream f(root + "/input/x1.bin", std::ios::binary);
        ASSERT_TRUE(f.good());
        f.read(reinterpret_cast<char*>(x1), x1ByteSize);
        ASSERT_EQ(f.gcount(), x1ByteSize);
    }
    {
        std::ifstream f(root + "/input/x2.bin", std::ios::binary);
        ASSERT_TRUE(f.good());
        f.read(reinterpret_cast<char*>(x2), x2ByteSize);
        ASSERT_EQ(f.gcount(), x2ByteSize);
    }

    // tiling 数据与 op_host/addcmul_tiling.cpp 的赋值保持一致（totalLength、tileNum、value）
    AddcmulTilingData* tilingData = reinterpret_cast<AddcmulTilingData*>(tiling);
    tilingData->totalLength = size;
    tilingData->tileNum = 16;
    tilingData->value = 1.1f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // 直接实例化 float 版本的模板核函数（与 tiling_key 的 DT_X=float 实例对应）
    ICPU_RUN_KF((addcmul<float>), numBlocks, input, x1, x2, y, workspace, tiling);

    // 将 output 数据保存到 bin 文件供 samples/sample.py verify 比对
    std::vector<uint8_t> yHost(yByteSize);
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }

    AscendC::GmFree(input);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
