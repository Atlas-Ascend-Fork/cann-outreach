/*!
 * \file test_addcmul.cpp
 * \brief 使用 samples/case.json 的 FP32 样例验证 Addcmul kernel。
 */

#include "addcmul_tiling.h"
#include "../../../op_kernel/addcmul.cpp"

#include <cstdlib>
#include <fstream>
#include <memory>
#include <new>
#include <string>
#include <gtest/gtest.h>

namespace {

bool ReadInput(const std::string& path, uint8_t* buffer, std::streamsize bytes)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != bytes) {
        return false;
    }
    file.seekg(0);
    return static_cast<bool>(file.read(reinterpret_cast<char*>(buffer), bytes));
}

TEST(AddcmulKernelTest, RunsFp32Sample)
{
    constexpr uint32_t elements = 8 * 2048;
    constexpr size_t bytes = elements * sizeof(float);
    constexpr uint32_t numBlocks = 8;
    constexpr AddcmulTilingData sampleTiling{elements, 8, 0.5f};

    const char* sampleDir = std::getenv("SAMPLE_DIR");
    ASSERT_NE(sampleDir, nullptr);
    const std::string root = sampleDir;
    const auto freeGm = [](uint8_t* buffer) {
        AscendC::GmFree(buffer);
    };
    using GmBuffer = std::unique_ptr<uint8_t, decltype(freeGm)>;
    const GmBuffer input(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)), freeGm);
    const GmBuffer x1(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)), freeGm);
    const GmBuffer x2(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)), freeGm);
    const GmBuffer y(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)), freeGm);
    const GmBuffer workspace(static_cast<uint8_t*>(AscendC::GmAlloc(32)), freeGm);
    const GmBuffer tiling(static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(sampleTiling))), freeGm);
    ASSERT_TRUE(input && x1 && x2 && y && workspace && tiling);

    ASSERT_TRUE(ReadInput(root + "/input/input.bin", input.get(), bytes));
    ASSERT_TRUE(ReadInput(root + "/input/x1.bin", x1.get(), bytes));
    ASSERT_TRUE(ReadInput(root + "/input/x2.bin", x2.get(), bytes));

    new (tiling.get()) AddcmulTilingData(sampleTiling);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    ICPU_RUN_KF((addcmul<ADDCMUL_TPL_SCH_MODE_1>), numBlocks,
                input.get(), x1.get(), x2.get(), y.get(), workspace.get(), tiling.get());

    std::ofstream output(root + "/output/y.bin", std::ios::binary);
    output.write(reinterpret_cast<const char*>(y.get()), bytes);
    output.close();
    ASSERT_TRUE(output.good());
}

} // namespace
