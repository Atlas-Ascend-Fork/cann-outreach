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
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    ge::Format xFormat;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// 期望值与 op_host/addcmul_tiling.cpp 的 tiling 逻辑保持一致：
//   expectTilingKey:  ASCENDC_TPL_SEL_PARAM 按 dtype 选模板实例，DT_FLOAT 为第 0 个 -> 0
//   expectTilingData: AddcmulTilingData{totalLength=16384, tileNum=8, value=1.0f}
//                     按 int64 词打印首 8 字节 -> (8<<32)|16384 = 34359754752
//   expectWorkspaces: 本实现 workspace 为 0
static AddcmulTestParam testCases[] = {
    {"addcmul_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "34359754752 ", {0}, 64, 262144, 4096},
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

static void TestOneParamCase(const AddcmulTestParam &param)
{
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat}, {xShape, param.xDtype, param.xFormat}, {xShape, param.xDtype, param.xFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("value", Ops::Math::AnyValue::CreateFrom<float>(1.0)));
    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        param.tilingDataMaxSize);
    ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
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
