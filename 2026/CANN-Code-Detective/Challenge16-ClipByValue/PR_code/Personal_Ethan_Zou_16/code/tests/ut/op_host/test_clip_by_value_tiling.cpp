#include <cstring>
#include <iostream>
#include <stdexcept>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "clip_by_value_tiling_data.h"

namespace ClipByValueUT {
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
    bool mismatchedInput = false;
    bool mismatchedDtype = false;
    size_t mismatchedIndex = 1;
};

// Expected semantic fields, not a dump of padding bytes or template placeholders.
static const Case cases[] = {
    {"float32", {8, 2048}, ge::DT_FLOAT, true, 16384, 1024, 1024, 16},
    {"float16", {8, 2048}, ge::DT_FLOAT16, true, 16384, 2048, 2048, 8},
    {"tail_core", {1025}, ge::DT_FLOAT, true, 1025, 1024, 1024, 2},
    {"data_tail", {33}, ge::DT_FLOAT16, true, 33, 512, 512, 1},
    {"ub_tail", {100003}, ge::DT_FLOAT, true, 100003, 100352, 128, 1, 1, 4096},
    {"large_tile", {100003}, ge::DT_FLOAT, true, 100003, 100352, 8192, 1, 1},
    {"late_empty", {INT64_MAX, 0}, ge::DT_FLOAT, true, 0, 512, 512, 1},
    {"early_empty", {0, INT64_MAX}, ge::DT_FLOAT, true, 0, 512, 512, 1},
    {"empty", {0}, ge::DT_FLOAT, true, 0, 512, 512, 1},
    {"scalar", {}, ge::DT_FLOAT, true, 1, 512, 512, 1},
    {"bad_dtype", {1}, ge::DT_BF16, false, 0, 0, 0, 0},
    {"bad_shape", {-1}, ge::DT_FLOAT, false, 0, 0, 0, 0},
    {"overflow", {INT64_MAX}, ge::DT_FLOAT, false, 0, 0, 0, 0},
    {"no_cores", {1}, ge::DT_FLOAT, false, 0, 0, 0, 0, 0},
    {"no_ub", {1}, ge::DT_FLOAT, false, 0, 0, 0, 0, 64, 0},
    {"insufficient_tile", {1}, ge::DT_FLOAT, false, 0, 0, 0, 0, 64, 16},
    {"mismatched_shape", {1}, ge::DT_FLOAT, false, 0, 0, 0, 0, 64, 262144, true},
    {"mismatched_dtype", {1}, ge::DT_FLOAT, false, 0, 0, 0, 0, 64, 262144, false, true},
    {"upper_shape", {1}, ge::DT_FLOAT, false, 0, 0, 0, 0, 64, 262144, true, false, 2},
    {"upper_dtype", {1}, ge::DT_FLOAT, false, 0, 0, 0, 0, 64, 262144, false, true, 2},
};

class ClipByValueTilingTest : public testing::TestWithParam<Case> {};
struct ClipByValueCompileInfo {};

TEST_P(ClipByValueTilingTest, semantic_tiling_contract)
{
    const auto& param = GetParam();
    gert::StorageShape shape = {param.shape, param.shape};
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        {shape, param.dtype, ge::FORMAT_ND}};
    for (size_t i = 1; i < 3; ++i) {
        const bool mismatch = i == param.mismatchedIndex;
        gert::StorageShape current = mismatch && param.mismatchedInput
            ? gert::StorageShape{{2}, {2}} : shape;
        const auto dtype = mismatch && param.mismatchedDtype ? ge::DT_FLOAT16 : param.dtype;
        inputs.push_back({current, dtype, ge::FORMAT_ND});
    }
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        {shape, param.dtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    ClipByValueCompileInfo compileInfo;
    gert::TilingContextPara context("ClipByValue", inputs, outputs, attrs, &compileInfo,
        param.cores, param.ub, 4096);
    TilingInfo actual;
    if (!param.success) {
        EXPECT_FALSE(ExecuteTiling(context, actual)) << param.name;
        return;
    }
    ASSERT_TRUE(ExecuteTiling(context, actual)) << param.name;
    ASSERT_GE(actual.tilingDataSize, sizeof(ClipByValueTilingData));
    ClipByValueTilingData data;
    std::memcpy(&data, actual.tilingData.get(), sizeof(data));
    EXPECT_EQ(data.totalNum, param.total);
    EXPECT_EQ(data.blockFactor, param.block);
    EXPECT_EQ(data.ubFactor, param.tile);
    EXPECT_EQ(actual.blockNum, param.blocks);
    EXPECT_EQ(actual.tilingKey, param.dtype == ge::DT_FLOAT16 ? 0 : 1);
    const std::vector<int64_t> workspace{0};
    EXPECT_EQ(actual.workspaceSizes, workspace);
}

INSTANTIATE_TEST_SUITE_P(ClipByValueCases, ClipByValueTilingTest, testing::ValuesIn(cases));
} // namespace ClipByValueUT

TEST(ClipByValuePlatformInfoTest, SocNamesAreCaseInsensitive)
{
    for (const auto* name : {"Ascend910B", "ascend910b", "ASCEND910B", "AsCeNd910b",
                             "Ascend910B1", "ascend910b2", "ASCEND910B3", "AsCeNd910b4"}) {
        const auto platform = ResolveTestPlatformIdentity(name);
        EXPECT_EQ(platform.socVersion, "Ascend910B");
        EXPECT_EQ(platform.npuArch, "2201");
    }
    EXPECT_EQ(ResolveTestPlatformIdentity("Ascend910_93").npuArch, "2201");
    EXPECT_EQ(ResolveTestPlatformIdentity("Ascend950").npuArch, "3510");
    EXPECT_EQ(ResolveTestPlatformIdentity("Ascend310P").npuArch, "2002");
    EXPECT_EQ(ResolveTestPlatformIdentity("Ascend910").npuArch, "1001");
}

TEST(ClipByValuePlatformInfoTest, MissingOrUnsupportedSocFailsExplicitly)
{
    for (const auto* name : {"", "BUILD_SOC_VERSION", "unknown", "ascend310b",
                             "Ascend910B5", "Ascend910Bgarbage"}) {
        EXPECT_THROW(ResolveTestPlatformIdentity(name), std::invalid_argument);
    }
}
