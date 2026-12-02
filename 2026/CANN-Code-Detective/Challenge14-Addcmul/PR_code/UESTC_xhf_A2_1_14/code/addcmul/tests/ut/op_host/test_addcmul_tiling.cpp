#include <cstring>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "addcmul_tiling_data.h"

namespace {
struct AddcmulCompileInfo {} compileInfo;

void CheckTiling(ge::DataType dtype, float value, uint64_t cores, uint64_t ubSize,
                 uint64_t expectedCores, int64_t expectedBlock, int64_t expectedTile)
{
    gert::StorageShape shape = {{8, 2048}, {8, 2048}};
    using Desc = gert::TilingContextPara::TensorDescription;
    std::vector<Desc> inputs(3, {shape, dtype, ge::FORMAT_ND});
    std::vector<Desc> outputs{{shape, dtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    attrs.emplace_back("value", Ops::Math::AnyValue::CreateFrom<float>(value));
    gert::TilingContextPara param("Addcmul", inputs, outputs, attrs,
                                 &compileInfo, cores, ubSize, 4096);
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(param, result));
    ASSERT_EQ(result.tilingDataSize, sizeof(AddcmulTilingData));
    ASSERT_NE(result.tilingData, nullptr);
    AddcmulTilingData data{};
    std::memcpy(&data, result.tilingData.get(), sizeof(data));
    EXPECT_EQ(result.tilingKey, dtype == ge::DT_FLOAT16 ? 0 : 1);
    EXPECT_EQ(result.blockNum, expectedCores);
    EXPECT_EQ(data.totalNum, 16384);
    EXPECT_EQ(data.blockFactor, expectedBlock);
    EXPECT_EQ(data.ubFactor, expectedTile);
    EXPECT_FLOAT_EQ(data.value, value);
    EXPECT_EQ(data.reserved, 0U);
    ASSERT_EQ(result.workspaceSizes.size(), 1U);
    EXPECT_EQ(result.workspaceSizes[0], 0);
}

TEST(AddcmulTiling, Float32AndNonDefaultValue)
{
    CheckTiling(ge::DT_FLOAT, 0.5f, 64, 262144, 16, 1024, 256);
}
TEST(AddcmulTiling, Float16NegativeValue)
{
    CheckTiling(ge::DT_FLOAT16, -2.0f, 64, 262144, 16, 1024, 256);
}
TEST(AddcmulTiling, ZeroValueAndSingleCore)
{
    CheckTiling(ge::DT_FLOAT, 0.0f, 1, 262144, 1, 16384, 256);
}
TEST(AddcmulTiling, LimitedUnifiedBuffer)
{
    CheckTiling(ge::DT_FLOAT, 1.0f, 64, 5120, 16, 1024, 128);
}
} // namespace
