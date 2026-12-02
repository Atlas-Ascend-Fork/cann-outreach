#include "clip_by_value_tiling.h"
#include "../../../op_kernel/clip_by_value.cpp"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include "gtest/gtest.h"
#include "tikicpulib.h"

namespace {

void ReadTensor(const std::string& path, uint8_t* data, std::streamsize bytes)
{
    std::ifstream file(path, std::ios::binary);
    ASSERT_TRUE(file.is_open()) << path;
    file.read(reinterpret_cast<char*>(data), bytes);
    ASSERT_EQ(file.gcount(), bytes) << path;
}

TEST(ClipByValueKernelTest, Float32Sample)
{
    constexpr int64_t elements = 8 * 2048;
    constexpr int64_t block = 2048;
    constexpr int64_t tile = 1024;
    constexpr uint32_t blocks = elements / block;
    constexpr size_t bytes = elements * sizeof(float);
    constexpr uint32_t float32TilingKey = 1;
    const char* sampleDir = std::getenv("SAMPLE_DIR");
    ASSERT_NE(sampleDir, nullptr);
    const std::string root(sampleDir);
    const auto allocate = [](size_t bytes) {
        return std::unique_ptr<uint8_t, void (*)(uint8_t*)>(
            static_cast<uint8_t*>(AscendC::GmAlloc(bytes)),
            [](uint8_t* ptr) { AscendC::GmFree(ptr); });
    };

    auto x = allocate(bytes);
    auto lower = allocate(bytes);
    auto upper = allocate(bytes);
    auto y = allocate(bytes);
    auto workspace = allocate(32);
    auto tiling = allocate(sizeof(ClipByValueTilingData));
    ASSERT_TRUE(x && lower && upper && y && workspace && tiling);
    ASSERT_NO_FATAL_FAILURE(ReadTensor(root + "/input/x.bin", x.get(), bytes));
    ASSERT_NO_FATAL_FAILURE(ReadTensor(root + "/input/clip_value_min.bin", lower.get(), bytes));
    ASSERT_NO_FATAL_FAILURE(ReadTensor(root + "/input/clip_value_max.bin", upper.get(), bytes));
    const ClipByValueTilingData data{elements, block, tile};
    std::memcpy(tiling.get(), &data, sizeof(data));
    ICPU_SET_TILING_KEY(float32TilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((clip_by_value<1>), blocks, x.get(), lower.get(), upper.get(), y.get(),
                workspace.get(), tiling.get());

    std::ofstream output(root + "/output/y.bin", std::ios::binary);
    ASSERT_TRUE(output.is_open());
    output.write(reinterpret_cast<const char*>(y.get()), bytes);
    output.close();
    ASSERT_TRUE(output.good());
}

} // namespace
