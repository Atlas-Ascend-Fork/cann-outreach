#include <iostream>
#include <cstring>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "leakyrelu_tiling_data.h"

namespace LeakyreluUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Leakyrelu";

struct LeakyreluTestParam {
    std::string caseName;
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    ge::Format xFormat;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    LeakyreluTilingData expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// Validate structured fields rather than padding bytes in the float-containing TilingData.
static LeakyreluTestParam testCases[] = {
    {"leakyrelu_fp32_default", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL,
     {16384, 1024, 0.01F, 1024}, {0}, 64, 262144, 4096},
    {"leakyrelu_fp32_negative", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL,
     {16384, 1024, -0.2F, 1024}, {0}, 64, 262144, 4096},
    {"leakyrelu_fp32_gt_one", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL,
     {16384, 1024, 2.0F, 1024}, {0}, 64, 262144, 4096},
    {"leakyrelu_fp16_default", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND,
     {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL,
     {16384, 1024, 0.01F, 1024}, {0}, 64, 262144, 4096},
    {"leakyrelu_fp16_negative", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND,
     {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL,
     {16384, 1024, -0.2F, 1024}, {0}, 64, 262144, 4096},
    {"leakyrelu_fp16_gt_one", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND,
     {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL,
     {16384, 1024, 2.0F, 1024}, {0}, 64, 262144, 4096},
    {"leakyrelu_insufficient_ub", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL,
     {}, {}, 64, 8192, 4096},
};

class LeakyreluTilingTest : public testing::TestWithParam<LeakyreluTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "LeakyreluTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "LeakyreluTilingTest TearDown." << std::endl;
    }
};

struct LeakyreluCompileInfo {} compileInfo;

static void TestOneParamCase(const LeakyreluTestParam &param)
{
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("negative_slope", Ops::Math::AnyValue::CreateFrom<float>(param.expectTilingData.negativeSlope)));
    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        param.tilingDataMaxSize);
    TilingInfo info;
    const bool success = ExecuteTiling(tilingContextPara, info);
    ASSERT_EQ(success, param.status == ge::GRAPH_SUCCESS);
    if (!success) {
        return;
    }
    EXPECT_EQ(info.tilingKey, param.expectTilingKey);
    EXPECT_EQ(info.blockNum, 16U);
    ASSERT_EQ(info.workspaceSizes.size(), param.expectWorkspaces.size());
    for (size_t i = 0; i < param.expectWorkspaces.size(); ++i) {
        EXPECT_EQ(info.workspaceSizes[i], static_cast<int64_t>(param.expectWorkspaces[i]));
    }
    ASSERT_EQ(info.tilingDataSize, sizeof(LeakyreluTilingData));
    LeakyreluTilingData actual;
    std::memcpy(&actual, info.tilingData.get(), sizeof(actual));
    EXPECT_EQ(actual.totalNum, param.expectTilingData.totalNum);
    EXPECT_EQ(actual.blockFactor, param.expectTilingData.blockFactor);
    EXPECT_EQ(actual.ubFactor, param.expectTilingData.ubFactor);
    EXPECT_FLOAT_EQ(actual.negativeSlope, param.expectTilingData.negativeSlope);
}

TEST_P(LeakyreluTilingTest, tiling_test)
{
    const LeakyreluTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    LeakyreluTilingTests,
    LeakyreluTilingTest,
    testing::ValuesIn(testCases));

}
