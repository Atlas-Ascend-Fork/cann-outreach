#include <iostream>
#include <cstring>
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
    float value; // 属性：乘积缩放系数
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// tilingData 内存布局（按 int64 逐字比对）：{uint32 totalLength, uint32 tileNum, float value}
// word0 = totalLength | (tileNum << 32) = 16384 | (8 << 32) = 34359754752
static AddcmulTestParam testCases[] = {
    {"addcmul_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, 0.5f, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "34359754752 ", {0}, 64, 262144, 4096},
    {"addcmul_1", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, 0.25f, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "34359754752 ", {0}, 64, 262144, 4096},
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
    // 注入属性 value（Tiling 内经 GetAttrPointer<float>(0) 读取）
    std::vector<gert::TilingContextPara::OpAttr> attrs_ = {
        gert::TilingContextPara::OpAttr("value", Ops::Math::AnyValue::CreateFrom<float>(param.value))
    };

    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        param.tilingDataMaxSize);
    return tilingContextPara;
}

TEST_P(AddcmulTilingTest, tiling_test)
{
    const AddcmulTestParam &param = GetParam();
    gert::TilingContextPara tilingContextPara = BuildTilingContextPara(param);
    ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
}

// ExecuteTestCase 把 tilingData 按 int64 逐字比对，12 字节结构只能覆盖 word0
// (totalLength | tileNum << 32)，末尾的 float value 从未被校验。这里取回原始
// 字节直接断言 value 已正确写入 tilingData（0.5f / 0.25f 两个 case）。
TEST_P(AddcmulTilingTest, tiling_value_test)
{
    const AddcmulTestParam &param = GetParam();
    gert::TilingContextPara tilingContextPara = BuildTilingContextPara(param);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(AddcmulTilingData));

    AddcmulTilingData data{};
    std::memcpy(&data, tilingInfo.tilingData.get(), sizeof(AddcmulTilingData));
    EXPECT_EQ(data.totalLength, 16384u);
    EXPECT_EQ(data.tileNum, 8u);
    EXPECT_FLOAT_EQ(data.value, param.value) << "case: " << param.caseName;
}

INSTANTIATE_TEST_SUITE_P(
    AddcmulTilingTests,
    AddcmulTilingTest,
    testing::ValuesIn(testCases));

}
