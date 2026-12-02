#include <cstring>
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "addcmul_tiling_data.h"

namespace AddcmulUT {
struct Case {
    const char* name;
    std::initializer_list<int64_t> shape;
    ge::DataType dtype;
    bool success;
    int64_t total;
    int64_t block;
    int64_t tile;
    size_t blocks;
    uint64_t cores = 64;
    uint64_t ub = 262144;
    float attribute = 0.5f;
    bool includeAttribute = true;
    bool mismatchedInput = false;
};

// Expected semantic fields, not a dump of padding bytes or template placeholders.
static const Case cases[] = {
    {"float32", {8, 2048}, ge::DT_FLOAT, true, 16384, 1024, 1024, 16},
    {"float16", {8, 2048}, ge::DT_FLOAT16, true, 16384, 2048, 2048, 8},
    {"tail_core", {1025}, ge::DT_FLOAT, true, 1025, 1024, 1024, 2},
    {"ub_tail", {100003}, ge::DT_FLOAT, true, 100003, 100352, 64, 1, 1, 4096},
    {"empty", {0}, ge::DT_FLOAT, true, 0, 512, 512, 1},
    {"scalar", {}, ge::DT_FLOAT, true, 1, 512, 512, 1},
    {"bad_dtype", {1}, ge::DT_BF16, false, 0, 0, 0, 0},
    {"bad_shape", {-1}, ge::DT_FLOAT, false, 0, 0, 0, 0},
    {"no_cores", {1}, ge::DT_FLOAT, false, 0, 0, 0, 0, 0},
    {"no_ub", {1}, ge::DT_FLOAT, false, 0, 0, 0, 0, 64, 0},
    {"zero_attribute", {1}, ge::DT_FLOAT, true, 1, 512, 512, 1, 64, 262144, 0.0f},
    {"negative_attribute", {1}, ge::DT_FLOAT, true, 1, 512, 512, 1, 64, 262144, -0.25f},
    {"missing_attribute", {1}, ge::DT_FLOAT, false, 0, 0, 0, 0, 64, 262144, 0.5f, false},
    {"mismatched_shape", {1}, ge::DT_FLOAT, false, 0, 0, 0, 0, 64, 262144, 0.5f, true, true},
};

class AddcmulTilingTest : public testing::TestWithParam<Case> {};
struct AddcmulCompileInfo {};

TEST_P(AddcmulTilingTest, semantic_tiling_contract)
{
    const auto& param = GetParam();
    gert::StorageShape shape = {param.shape, param.shape};
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        {shape, param.dtype, ge::FORMAT_ND}};
    gert::StorageShape second = param.mismatchedInput
        ? gert::StorageShape{{2}, {2}} : shape;
    inputs.push_back({second, param.dtype, ge::FORMAT_ND});
    inputs.push_back({shape, param.dtype, ge::FORMAT_ND});
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        {shape, param.dtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    if (param.includeAttribute) {
        attrs.emplace_back("value", Ops::Math::AnyValue::CreateFrom<float>(param.attribute));
    }
    AddcmulCompileInfo compileInfo;
    gert::TilingContextPara context("Addcmul", inputs, outputs, attrs, &compileInfo,
        param.cores, param.ub, 4096);
    TilingInfo actual;
    if (!param.success) {
        EXPECT_FALSE(ExecuteTiling(context, actual)) << param.name;
        return;
    }
    ASSERT_TRUE(ExecuteTiling(context, actual)) << param.name;
    ASSERT_GE(actual.tilingDataSize, sizeof(AddcmulTilingData));
    AddcmulTilingData data;
    std::memcpy(&data, actual.tilingData.get(), sizeof(data));
    EXPECT_EQ(data.totalNum, param.total);
    EXPECT_EQ(data.blockFactor, param.block);
    EXPECT_EQ(data.ubFactor, param.tile);
    EXPECT_EQ(actual.blockNum, param.blocks);
    EXPECT_EQ(actual.tilingKey, param.dtype == ge::DT_FLOAT16 ? 0 : 1);
    const std::vector<int64_t> workspace{0};
    EXPECT_EQ(actual.workspaceSizes, workspace);
    EXPECT_FLOAT_EQ(data.value, param.attribute);
}

INSTANTIATE_TEST_SUITE_P(AddcmulCases, AddcmulTilingTest, testing::ValuesIn(cases));
} // namespace AddcmulUT
