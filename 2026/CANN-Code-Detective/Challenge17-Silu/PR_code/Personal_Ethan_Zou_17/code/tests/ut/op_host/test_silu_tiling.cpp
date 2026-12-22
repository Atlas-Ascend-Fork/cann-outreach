#include <cstring>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"
#include "tiling_api.h"

namespace SiluUT {
struct Case {
    const char* name;
    std::initializer_list<int64_t> shape;
    ge::DataType dtype;
    bool success;
    int64_t total;
    int64_t block;
    size_t blocks;
    uint64_t cores = 64;
    uint64_t ub = 262144;
};
static const Case cases[] = {
    {"float32", {8, 2048}, ge::DT_FLOAT, true, 16384, 1024, 16},
    {"float16", {8, 2048}, ge::DT_FLOAT16, true, 16384, 2048, 8},
    {"tail_core", {1025}, ge::DT_FLOAT, true, 1025, 1024, 2},
    {"data_tail", {33}, ge::DT_FLOAT16, true, 33, 512, 1},
    {"ub_tail", {100003}, ge::DT_FLOAT, true, 100003, 100352, 1, 1, 4096},
    {"large_tile", {100003}, ge::DT_FLOAT, true, 100003, 100352, 1, 1},
    {"late_empty", {INT64_MAX, 0}, ge::DT_FLOAT, true, 0, 512, 1},
    {"early_empty", {0, INT64_MAX}, ge::DT_FLOAT, true, 0, 512, 1},
    {"empty", {0}, ge::DT_FLOAT, true, 0, 512, 1},
    {"scalar", {}, ge::DT_FLOAT, true, 1, 512, 1},
    {"bad_dtype", {1}, ge::DT_BF16, false, 0, 0, 0},
    {"bad_shape", {-1}, ge::DT_FLOAT, false, 0, 0, 0},
    {"overflow", {INT64_MAX}, ge::DT_FLOAT, false, 0, 0, 0},
    {"no_cores", {1}, ge::DT_FLOAT, false, 0, 0, 0, 0},
    {"no_ub", {1}, ge::DT_FLOAT, false, 0, 0, 0, 64, 0},
    {"insufficient_tile", {1}, ge::DT_FLOAT, false, 0, 0, 0, 64, 16},
};
class SiluTilingTest : public testing::TestWithParam<Case> {};
struct SiluCompileInfo {};
TEST_P(SiluTilingTest, semantic_tiling_contract)
{
    const auto& param = GetParam();
    gert::StorageShape shape = {param.shape, param.shape};
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {{shape, param.dtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {{shape, param.dtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    SiluCompileInfo compileInfo;
    gert::TilingContextPara context("Silu", inputs, outputs, attrs, &compileInfo, param.cores, param.ub, 4096);
    TilingInfo actual;
    if (!param.success) {
        EXPECT_FALSE(ExecuteTiling(context, actual)) << param.name;
        return;
    }
    ASSERT_TRUE(ExecuteTiling(context, actual)) << param.name;
    ASSERT_GE(actual.tilingDataSize, sizeof(SiluTilingData));
    SiluTilingData data;
    std::memcpy(&data, actual.tilingData.get(), sizeof(data));
    EXPECT_EQ(data.totalNum, param.total);
    EXPECT_EQ(data.blockFactor, param.block);
    EXPECT_EQ(actual.blockNum, param.blocks);
    EXPECT_EQ(actual.tilingKey, param.dtype == ge::DT_FLOAT16 ? 0 : 1);
    const std::vector<int64_t> workspace{0};
    EXPECT_EQ(actual.workspaceSizes, workspace);
    ASSERT_GT(data.ubFactor, 0);
    EXPECT_LE(data.ubFactor, std::min(data.blockFactor, SiluConfig::MAX_TILE_ELEMENTS));
    const int64_t typeSize = param.dtype == ge::DT_FLOAT16 ? 2 : 4;
    EXPECT_EQ(data.ubFactor % (SiluConfig::VECTOR_ALIGN_BYTES / typeSize), 0);
    uint32_t maxTmp = std::numeric_limits<uint32_t>::max(), minTmp = maxTmp;
    AscendC::GetSigmoidMaxMinTmpSize(ge::Shape({data.ubFactor}), sizeof(float), false, maxTmp, minTmp);
    ASSERT_NE(maxTmp, std::numeric_limits<uint32_t>::max());
    ASSERT_LE(minTmp, maxTmp);
    EXPECT_LE(data.ubFactor * SiluConfig::BufferBytesPerElement(typeSize) + maxTmp, param.ub);
}
INSTANTIATE_TEST_SUITE_P(SiluCases, SiluTilingTest, testing::ValuesIn(cases));
} // namespace SiluUT

TEST(SiluPlatformInfoTest, SocNamesAreCaseInsensitive)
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

TEST(SiluPlatformInfoTest, MissingOrUnsupportedSocFailsExplicitly)
{
    for (const auto* name : {"", "BUILD_SOC_VERSION", "unknown", "ascend310b",
                             "Ascend910B5", "Ascend910Bgarbage"}) {
        EXPECT_THROW(ResolveTestPlatformIdentity(name), std::invalid_argument);
    }
}
