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
    const char* sampleDir = std::getenv("SAMPLE_DIR");
    ASSERT_NE(sampleDir, nullptr);
    const std::string root(sampleDir);
    const auto freeGm = [](uint8_t* ptr) { AscendC::GmFree(ptr); };
    const auto allocGm = [freeGm](size_t bytes) {
        return std::unique_ptr<uint8_t, decltype(freeGm)>(
            static_cast<uint8_t*>(AscendC::GmAlloc(bytes)), freeGm);
    };
    const auto input = allocGm(inputByteSize);
    ASSERT_NE(input.get(), nullptr);
    const auto x1 = allocGm(x1ByteSize);
    ASSERT_NE(x1.get(), nullptr);
    const auto x2 = allocGm(x2ByteSize);
    ASSERT_NE(x2.get(), nullptr);
    const auto y = allocGm(yByteSize);
    ASSERT_NE(y.get(), nullptr);
    const auto workspace = allocGm(32);
    ASSERT_NE(workspace.get(), nullptr);
    const auto tiling = allocGm(tilingDataSize);
    ASSERT_NE(tiling.get(), nullptr);

    const auto readInput = [&root](const char* filename, uint8_t* buffer, std::streamsize bytes) {
        const auto path = root + "/input/" + filename;
        std::ifstream stream(path, std::ios::binary);
        ASSERT_TRUE(stream.read(reinterpret_cast<char*>(buffer), bytes)) << path;
    };
    ASSERT_NO_FATAL_FAILURE(readInput("input.bin", input.get(), inputByteSize));
    ASSERT_NO_FATAL_FAILURE(readInput("x1.bin", x1.get(), x1ByteSize));
    ASSERT_NO_FATAL_FAILURE(readInput("x2.bin", x2.get(), x2ByteSize));

    std::memset(tiling.get(), 0, tilingDataSize);
    auto* tilingData = reinterpret_cast<AddcmulTilingData*>(tiling.get());
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = 1024;
    tilingData->value = 0.5f;

    // 与 float32 分支对应。
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF((addcmul<1>), numBlocks, input.get(), x1.get(), x2.get(),
        y.get(), workspace.get(), tiling.get());

    const auto outputPath = root + "/output/y.bin";
    std::ofstream output(outputPath, std::ios::binary);
    ASSERT_TRUE(output.write(reinterpret_cast<const char*>(y.get()), yByteSize)) << outputPath;
    output.close();
    ASSERT_TRUE(output) << outputPath;
}
