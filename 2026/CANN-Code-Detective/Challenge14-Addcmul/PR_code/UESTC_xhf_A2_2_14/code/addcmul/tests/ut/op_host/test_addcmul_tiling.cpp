#include <cstring>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "addcmul_tiling_data.h"

namespace AddcmulUT {
struct Case {
    const char* name;
    int64_t count;
    ge::DataType dtype;
    float value;
    size_t blocks;
    int64_t blockFactor;
    int64_t ubFactor;
};
const Case cases[] = {
    {"aligned_f32", 16384, ge::DT_FLOAT, 0.5f, 16, 1024, 256},
    {"aligned_f16", 16384, ge::DT_FLOAT16, 0.5f, 16, 1024, 256},
    {"tail_f32", 1031, ge::DT_FLOAT, -0.125f, 2, 520, 256},
    {"tail_f16", 1031, ge::DT_FLOAT16, -0.125f, 2, 528, 256},
    {"zero_scale", 16384, ge::DT_FLOAT, 0.0f, 16, 1024, 256},
    {"small", 3, ge::DT_FLOAT16, 1.0f, 1, 16, 16},
    {"empty", 0, ge::DT_FLOAT, 1.0f, 1, 8, 8},
};
struct AddcmulCompileInfo {} compileInfo;
class AddcmulTilingTest : public testing::TestWithParam<Case> {};

TEST_P(AddcmulTilingTest, FieldsAndLaunch)
{
    const auto& c = GetParam();
    gert::StorageShape shape{{1, c.count}, {1, c.count}};
    using Desc = gert::TilingContextPara::TensorDescription;
    std::vector<Desc> inputs(3, {shape, c.dtype, ge::FORMAT_ND});
    std::vector<Desc> outputs{{shape, c.dtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs{
        {"value", Ops::Math::AnyValue::CreateFrom<float>(c.value)}};
    gert::TilingContextPara context("Addcmul", inputs, outputs, attrs,
                                  &compileInfo, 64, 262144, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info)) << c.name;
    EXPECT_EQ(info.tilingKey, c.dtype == ge::DT_FLOAT16 ? 0 : 1);
    EXPECT_EQ(info.blockNum, c.blocks);
    EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>{0});
    ASSERT_EQ(info.tilingDataSize, sizeof(AddcmulTilingData));
    AddcmulTilingData actual;
    std::memcpy(&actual, info.tilingData.get(), sizeof(actual));
    EXPECT_EQ(actual.totalNum, c.count);
    EXPECT_EQ(actual.blockFactor, c.blockFactor);
    EXPECT_EQ(actual.ubFactor, c.ubFactor);
    EXPECT_FLOAT_EQ(actual.value, c.value);
}
INSTANTIATE_TEST_SUITE_P(Addcmul, AddcmulTilingTest, testing::ValuesIn(cases));
} // namespace AddcmulUT
