/*!
 * \file test_addcmul.cpp
 * \brief Addcmul CPU Kernel UT for both schedule modes.
 */
#include <cstring>
#include <memory>

#include "gtest/gtest.h"
#include "addcmul_tiling.h"
#include "../../../op_kernel/addcmul.cpp"

namespace {
struct GmDeleter {
    void operator()(uint8_t* ptr) const
    {
        AscendC::GmFree(ptr);
    }
};
using GmBuffer = std::unique_ptr<uint8_t, GmDeleter>;

GmBuffer AllocateGm(size_t bytes)
{
    return GmBuffer(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)));
}

template <typename T, uint32_t Mode>
void CheckKernel(size_t count, uint32_t blocks, const AddcmulTilingData& tilingData)
{
    const size_t bytes = count * sizeof(T);
    auto input = AllocateGm(bytes);
    auto x1 = AllocateGm(bytes);
    auto x2 = AllocateGm(bytes);
    auto y = AllocateGm(bytes);
    auto workspace = AllocateGm(32);
    auto tiling = AllocateGm(sizeof(tilingData));
    ASSERT_TRUE(input && x1 && x2 && y && workspace && tiling);
    std::memset(y.get(), 0, bytes);
    std::memcpy(tiling.get(), &tilingData, sizeof(tilingData));

    auto* inputData = reinterpret_cast<T*>(input.get());
    auto* x1Data = reinterpret_cast<T*>(x1.get());
    auto* x2Data = reinterpret_cast<T*>(x2.get());
    for (size_t i = 0; i < count; ++i) {
        inputData[i] = static_cast<T>(static_cast<float>(i % 13) + 1.0f);
        x1Data[i] = static_cast<T>(static_cast<float>(i % 7) - 3.0f);
        x2Data[i] = static_cast<T>(static_cast<float>(i % 11) - 5.0f);
    }

    ICPU_SET_TILING_KEY(Mode);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((addcmul<Mode>), blocks, input.get(), x1.get(), x2.get(), y.get(), workspace.get(), tiling.get());

    const auto* output = reinterpret_cast<const T*>(y.get());
    for (size_t i = 0; i < count; ++i) {
        // All inputs and results are exactly representable in FP16 and FP32.
        const float expected = static_cast<float>(inputData[i]) +
            tilingData.value * static_cast<float>(x1Data[i]) * static_cast<float>(x2Data[i]);
        ASSERT_EQ(static_cast<float>(output[i]), expected) << "element " << i;
    }
}

TEST(AddcmulKernelTest, Float32MultipleTiles)
{
    CheckKernel<float, ADDCMUL_TPL_SCH_MODE_1>(192, 1, {3, 0, 64, 64, 0.5f, 0});
}

TEST(AddcmulKernelTest, Float16AlignedTwoBlocks)
{
    CheckKernel<half, ADDCMUL_TPL_SCH_MODE_0>(256, 2, {1, 0, 128, 128, -0.5f, 0});
}

TEST(AddcmulKernelTest, Float16UnalignedTail)
{
    CheckKernel<half, ADDCMUL_TPL_SCH_MODE_0>(129, 1, {1, 0, 128, 128, -0.5f, 1});
}
}  // namespace
