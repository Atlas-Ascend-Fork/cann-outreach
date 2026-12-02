#include <cstring>
#include <limits>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "leakyrelu_tiling_data.h"

namespace {
void CheckTiling(std::initializer_list<int64_t> dims, ge::DataType dtype, float slope,
                 int64_t total, int64_t block, int64_t tile, size_t blocks,
                 bool success = true, uint64_t cores = 40, uint64_t ubBytes = 192 * 1024)
{
    gert::StorageShape shape{dims, dims};
    std::vector<gert::TilingContextPara::TensorDescription> tensors{{shape, dtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    attrs.emplace_back("negative_slope", Ops::Math::AnyValue::CreateFrom<float>(slope));
    gert::TilingContextPara context("Leakyrelu", tensors, tensors, attrs, nullptr, cores, ubBytes, 4096);
    TilingInfo info;
    if (!success) {
        EXPECT_FALSE(ExecuteTiling(context, info));
        return;
    }
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(LeakyreluTilingData));
    ASSERT_NE(info.tilingData.get(), nullptr);
    LeakyreluTilingData data{};
    std::memcpy(&data, info.tilingData.get(), sizeof(data));
    EXPECT_EQ(data.totalNum, total);
    EXPECT_EQ(data.blockFactor, block);
    EXPECT_EQ(data.ubFactor, tile);
    EXPECT_FLOAT_EQ(data.negativeSlope, slope);
    EXPECT_EQ(data.reserved, 0U);
    EXPECT_EQ(info.tilingKey, dtype == ge::DT_FLOAT16 ? 0 : 1);
    EXPECT_EQ(info.blockNum, blocks);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 0);
    if (total > 0) {
        const uint64_t requiredUb = 4 * data.ubFactor * (dtype == ge::DT_FLOAT ? 4 : 2) +
                                    4 * data.ubFactor * sizeof(float) + 1024;
        EXPECT_LE(requiredUb, ubBytes);
    }
}
TEST(LeakyreluTiling, OfficialFloat32) { CheckTiling({8,2048}, ge::DT_FLOAT, .01f, 16384,1024,1024,16); }
TEST(LeakyreluTiling, OfficialFloat16) { CheckTiling({8,2048}, ge::DT_FLOAT16, .01f, 16384,1024,1024,16); }
TEST(LeakyreluTiling, ZeroSlope) { CheckTiling({1001}, ge::DT_FLOAT, 0.f, 1001,1008,1008,1); }
TEST(LeakyreluTiling, NegativeSlope) { CheckTiling({1}, ge::DT_FLOAT16, -.5f, 1,16,16,1); }
TEST(LeakyreluTiling, TailCore) { CheckTiling({32769}, ge::DT_FLOAT, .125f, 32769,1000,1000,33); }
TEST(LeakyreluTiling, MultiTile) { CheckTiling({100000}, ge::DT_FLOAT, .01f, 100000,50000,4096,2,true,2); }
TEST(LeakyreluTiling, LimitedUb) { CheckTiling({100000}, ge::DT_FLOAT, .01f, 100000, 50000, 128, 2, true, 2, 5120); }
TEST(LeakyreluTiling, Empty) { CheckTiling({0}, ge::DT_FLOAT, .01f, 0,0,0,1); }
TEST(LeakyreluTiling, UnsupportedDtype) { CheckTiling({8,2048}, ge::DT_BF16, .01f, 0,0,0,0,false); }
TEST(LeakyreluTiling, NegativeDimension) { CheckTiling({-1}, ge::DT_FLOAT, .01f, 0,0,0,0,false); }
TEST(LeakyreluTiling, Overflow) { CheckTiling({std::numeric_limits<int64_t>::max(),2}, ge::DT_FLOAT, .01f, 0,0,0,0,false); }
TEST(LeakyreluTiling, InvalidSlope) { CheckTiling({8}, ge::DT_FLOAT, std::numeric_limits<float>::quiet_NaN(), 0,0,0,0,false); }
}
