#include <cstring>
#include <iostream>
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
    std::initializer_list<int64_t> inputShape;
    ge::DataType inputDtype;
    ge::Format inputFormat;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
    float attrSlope;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// 期望值对应 op_host/leakyrelu_tiling.cpp 的实现：
//   tilingData = {totalLength=16384(uint32), tileNum=16(uint32), negativeSlope(float)}，workspace = {0}
//   raw tiling 数据按 int64 序列化（12 字节紧凑结构仅含 1 个 int64 字）：
//   word0 = totalLength | (tileNum << 32) = 16384 | (16 << 32) = 68719493120
//   注意：negativeSlope 位于偏移 8..11 的 float，不落入 int64 序列化字符串（见下 word0 说明），
//   其下发链路经 kernel UT（tilingData.negativeSlope）端到端验证
//   expectTilingKey：模板 tilingKey 从 0 开始编号，DT_X=float 对应第 0 个 SEL 实例 → 0，float16 → 1
static LeakyreluTestParam testCases[] = {
    {"leakyrelu_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, 0.01f, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "68719493120 ", {0}, 64, 262144, 4096},
    {"leakyrelu_1", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, 0.01f, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "68719493120 ", {0}, 64, 262144, 4096},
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

static gert::TilingContextPara BuildTilingContextPara(const LeakyreluTestParam &param)
{
    gert::StorageShape inputShape = {param.inputShape, param.inputShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{inputShape, param.inputDtype, param.inputFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("negative_slope", Ops::Math::AnyValue::CreateFrom<float>(param.attrSlope)));

    return gert::TilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        param.tilingDataMaxSize);
}

static void TestOneParamCase(const LeakyreluTestParam &param)
{
    gert::TilingContextPara tilingContextPara = BuildTilingContextPara(param);
    ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
}

// 字段级断言：逐字段校验 tilingData（含属性 negative_slope 的下发链路）
TEST_P(LeakyreluTilingTest, tiling_data_fields_test)
{
    const LeakyreluTestParam &param = GetParam();
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(BuildTilingContextPara(param), info));
    EXPECT_EQ(info.tilingKey, param.expectTilingKey);
    EXPECT_EQ(info.blockNum, 8UL);
    ASSERT_GE(info.tilingDataSize, sizeof(LeakyreluTilingData));
    LeakyreluTilingData fields;
    memcpy(&fields, info.tilingData.get(), sizeof(fields));
    EXPECT_EQ(fields.totalLength, 16384u);
    EXPECT_EQ(fields.tileNum, 16u);
    EXPECT_FLOAT_EQ(fields.negativeSlope, param.attrSlope);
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
