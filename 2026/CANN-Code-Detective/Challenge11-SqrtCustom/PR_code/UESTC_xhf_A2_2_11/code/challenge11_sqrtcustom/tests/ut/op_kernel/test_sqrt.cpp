#include "sqrt_tiling.h"
#include "../../../op_kernel/sqrt.cpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"

namespace {
struct GmBuffer {
    uint8_t* data;
    explicit GmBuffer(size_t bytes) : data(static_cast<uint8_t*>(AscendC::GmAlloc(bytes))) {}
    ~GmBuffer() { if (data != nullptr) { AscendC::GmFree(data); } }
    GmBuffer(const GmBuffer&) = delete;
    GmBuffer& operator=(const GmBuffer&) = delete;
};

template <typename T, uint32_t Key>
void RunCase(int64_t total, int64_t blockLength, int64_t tileLength,
             const char* inputFile = nullptr, const char* outputFile = nullptr)
{
    const size_t bytes = total * sizeof(T);
    const uint32_t blocks = (total + blockLength - 1) / blockLength;
    std::vector<T> input(total);
    for (int64_t i = 0; i < total; ++i) {
        const float value = static_cast<float>(i % 97) * 0.125F;
        input[i] = static_cast<T>(value * value);
    }
    if (inputFile != nullptr) {
        std::ifstream stream(inputFile, std::ios::binary);
        ASSERT_TRUE(stream.is_open()) << inputFile;
        stream.read(reinterpret_cast<char*>(input.data()), bytes);
        ASSERT_EQ(stream.gcount(), static_cast<std::streamsize>(bytes));
        ASSERT_EQ(stream.peek(), std::char_traits<char>::eof());
    }
    GmBuffer x(bytes), y(bytes), workspace(32), tiling(sizeof(SqrtTilingData));
    ASSERT_NE(x.data, nullptr);
    ASSERT_NE(y.data, nullptr);
    ASSERT_NE(workspace.data, nullptr);
    ASSERT_NE(tiling.data, nullptr);
    std::memcpy(x.data, input.data(), bytes);
    std::memset(y.data, 0xff, bytes);
    std::memset(tiling.data, 0, sizeof(SqrtTilingData));
    SqrtTilingData params{};
    params.totalNum = total;
    params.blockFactor = blockLength;
    params.ubFactor = tileLength;
    std::memcpy(tiling.data, &params, sizeof(params));
    ICPU_SET_TILING_KEY(Key);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if constexpr (Key == 0) {
        ICPU_RUN_KF((sqrt<0>), blocks, x.data, y.data, workspace.data, tiling.data);
    } else {
        ICPU_RUN_KF((sqrt<1>), blocks, x.data, y.data, workspace.data, tiling.data);
    }
    std::vector<T> output(total);
    std::memcpy(output.data(), y.data, bytes);
    for (int64_t i = 0; i < total; ++i) {
        const float expected = std::sqrt(static_cast<float>(input[i]));
        const float tolerance = (Key == 0 ? 0.002F : 0.00002F) * (1.0F + expected);
        ASSERT_NEAR(static_cast<float>(output[i]), expected, tolerance) << "element " << i;
    }
    if (outputFile != nullptr) {
        std::ofstream stream(outputFile, std::ios::binary);
        ASSERT_TRUE(stream.is_open());
        stream.write(reinterpret_cast<const char*>(output.data()), bytes);
        ASSERT_TRUE(stream.good());
    }
}
} // namespace

TEST(SqrtKernelTest, Float32MultiCoreAndMultipleTiles)
{
    const std::string input = std::string(SQRT_TEST_DATA_DIR) + "/float32_input_sqrt_x.bin";
    RunCase<float, 1>(16384, 1024, 256, input.c_str(), "float32_output_sqrt_0.bin");
}
TEST(SqrtKernelTest, Float32UnalignedTail) { RunCase<float, 1>(1025, 520, 256); }
TEST(SqrtKernelTest, Float16UnalignedTail) { RunCase<half, 0>(1025, 528, 256); }
TEST(SqrtKernelTest, SingleElement) { RunCase<float, 1>(1, 8, 8); }
