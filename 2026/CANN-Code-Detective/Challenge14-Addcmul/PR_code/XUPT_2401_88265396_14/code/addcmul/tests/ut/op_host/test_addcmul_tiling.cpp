#include <cstring>
#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace AddcmulUT {
namespace {

struct TilingCase {
    ge::DataType dtype;
    float value;
    uint32_t expectedMode;
};

class AddcmulTilingTest : public testing::TestWithParam<TilingCase> {};

TEST_P(AddcmulTilingTest, WritesExpectedTiling)
{
    const auto& testCase = GetParam();
    const gert::StorageShape shape = {{8, 2048}, {8, 2048}};
    const gert::TilingContextPara::TensorDescription tensorDesc = {shape, testCase.dtype, ge::FORMAT_ND};
    const std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"value", Ops::Math::AnyValue::CreateFrom<float>(testCase.value)}
    };
    struct {} compileInfo;
    const gert::TilingContextPara context(
        "Addcmul", {tensorDesc, tensorDesc, tensorDesc}, {tensorDesc}, attrs, &compileInfo, 64, 262144, 4096);

    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(context, result));
    EXPECT_EQ(result.tilingKey, GET_TPL_TILING_KEY({testCase.expectedMode}));
    EXPECT_EQ(result.blockNum, 8U);
    EXPECT_EQ(result.workspaceSizes, std::vector<int64_t>{0});
    ASSERT_EQ(result.tilingDataSize, sizeof(AddcmulTilingData));

    AddcmulTilingData data{};
    std::memcpy(&data, result.tilingData.get(), sizeof(data));
    EXPECT_EQ(data.totalLength, 8U * 2048U);
    EXPECT_EQ(data.tileNum, 8U);
    EXPECT_FLOAT_EQ(data.value, testCase.value);
}

INSTANTIATE_TEST_SUITE_P(
    AddcmulTilingTests,
    AddcmulTilingTest,
    testing::Values(
        TilingCase{ge::DT_FLOAT, 0.5f, ADDCMUL_TPL_SCH_MODE_1},
        TilingCase{ge::DT_FLOAT16, 0.25f, ADDCMUL_TPL_SCH_MODE_0}));

} // namespace
} // namespace AddcmulUT
