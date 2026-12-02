#include <cstring>
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "addcmul_tiling_data.h"

namespace AddcmulUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Addcmul";

struct AddcmulTestParam {
    std::string caseName;
    std::initializer_list<int64_t> inputShape;
    ge::DataType inputDtype;
    ge::Format inputFormat;
    std::initializer_list<int64_t> x1Shape;
    ge::DataType x1Dtype;
    ge::Format x1Format;
    std::initializer_list<int64_t> x2Shape;
    ge::DataType x2Dtype;
    ge::Format x2Format;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
    float attrValue;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// 期望值对应 op_host/addcmul_tiling.cpp 的实现：
//   tilingData = {totalLength=16384(uint32), tileNum=16(uint32), value(float)}，workspace = {0}
//   raw tiling 数据按 int64 序列化（12 字节 → 1 个 int64 字）：
//   word0 = totalLength | (tileNum << 32) = 16384 | (16 << 32) = 68719493120
//   expectTilingKey：模板 tilingKey 从 0 开始编号，DT_X=float 对应第 0 个 SEL 实例 → 0，float16 → 1
//   属性 value 经 kernel UT 端到端验证（tilingData.value 下发链路）
static AddcmulTestParam testCases[] = {
    {"addcmul_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, 2.5f, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "68719493120 ", {0}, 64, 262144, 4096},
    {"addcmul_1", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, 2.5f, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "68719493120 ", {0}, 64, 262144, 4096},
};

class AddcmulTilingTest : public testing::TestWithParam<AddcmulTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "AddcmulTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "AddcmulTilingTest TearDown." << std::endl;
    }
};

struct AddcmulCompileInfo {} compileInfo;

static gert::TilingContextPara BuildTilingContextPara(const AddcmulTestParam &param)
{
    gert::StorageShape inputShape = {param.inputShape, param.inputShape};
    gert::StorageShape x1Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape x2Shape = {param.x2Shape, param.x2Shape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{inputShape, param.inputDtype, param.inputFormat},
         {x1Shape, param.x1Dtype, param.x1Format},
         {x2Shape, param.x2Dtype, param.x2Format}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("value", Ops::Math::AnyValue::CreateFrom<float>(param.attrValue)));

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

static void TestOneParamCase(const AddcmulTestParam &param)
{
    gert::TilingContextPara tilingContextPara = BuildTilingContextPara(param);
    ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
}

// 字段级断言：逐字段校验 tilingData（含属性 value 的下发链路）
TEST_P(AddcmulTilingTest, tiling_data_fields_test)
{
    const AddcmulTestParam &param = GetParam();
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(BuildTilingContextPara(param), info));
    EXPECT_EQ(info.tilingKey, param.expectTilingKey);
    EXPECT_EQ(info.blockNum, 8UL);
    ASSERT_GE(info.tilingDataSize, sizeof(AddcmulTilingData));
    AddcmulTilingData fields;
    memcpy(&fields, info.tilingData.get(), sizeof(fields));
    EXPECT_EQ(fields.totalLength, 16384u);
    EXPECT_EQ(fields.tileNum, 16u);
    EXPECT_FLOAT_EQ(fields.value, param.attrValue);
}

TEST_P(AddcmulTilingTest, tiling_test)
{
    const AddcmulTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    AddcmulTilingTests,
    AddcmulTilingTest,
    testing::ValuesIn(testCases));

}
