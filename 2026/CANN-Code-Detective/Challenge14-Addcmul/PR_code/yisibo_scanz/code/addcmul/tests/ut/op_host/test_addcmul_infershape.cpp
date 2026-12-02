#include <iostream>
#include <gtest/gtest.h>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

namespace AddcmulUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Addcmul";

struct AddcmulInferParam {
    std::string caseName;
    std::initializer_list<int64_t> inputShape;
    std::initializer_list<int64_t> x1Shape;
    std::initializer_list<int64_t> x2Shape;
    std::initializer_list<int64_t> yShape;
    ge::graphStatus status;
    std::vector<std::vector<int64_t>> expectYShape;
};

// kernel 按扁平一维索引直读三输入 GM，不支持广播：
//   三输入同 shape → GRAPH_SUCCESS，y 复制 input 形状；
//   x1/x2 任一与 input 不一致（广播）→ GRAPH_FAILED（防 GM 越界读）
static AddcmulInferParam inferCases[] = {
    // 同 shape：题面 (8,2048)
    {"addcmul_infershape_same_8x2048", {8, 2048}, {8, 2048}, {8, 2048}, {8, 2048}, ge::GRAPH_SUCCESS, {{8, 2048}}},
    // 同 shape：一维 1000
    {"addcmul_infershape_same_1000", {1000}, {1000}, {1000}, {1000}, ge::GRAPH_SUCCESS, {{1000}}},
    // x1 广播：{4,2048} 与 input {8,2048} 不一致 → 拒绝
    {"addcmul_infershape_x1_mismatch", {8, 2048}, {4, 2048}, {8, 2048}, {8, 2048}, ge::GRAPH_FAILED, {}},
    // x2 广播：{1} 与 input {8,2048} 不一致 → 拒绝
    {"addcmul_infershape_x2_mismatch", {8, 2048}, {8, 2048}, {1}, {8, 2048}, ge::GRAPH_FAILED, {}},
};

class AddcmulInfershapeTest : public testing::TestWithParam<AddcmulInferParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "AddcmulInfershapeTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "AddcmulInfershapeTest TearDown." << std::endl;
    }
};

static void TestOneParamCase(const AddcmulInferParam &param)
{
    gert::StorageShape inputShape = {param.inputShape, param.inputShape};
    gert::StorageShape x1Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape x2Shape = {param.x2Shape, param.x2Shape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::InfershapeContextPara::TensorDescription> inputTensorDesc_(
        {{inputShape, ge::DT_FLOAT, ge::FORMAT_ND},
        {x1Shape, ge::DT_FLOAT, ge::FORMAT_ND},
        {x2Shape, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<gert::InfershapeContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, ge::DT_FLOAT, ge::FORMAT_ND}});
    gert::InfershapeContextPara infershapeContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_);
    ExecuteTestCase(infershapeContextPara, param.status, param.expectYShape);
}

TEST_P(AddcmulInfershapeTest, infershape_test)
{
    const AddcmulInferParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    AddcmulInfershapeTests,
    AddcmulInfershapeTest,
    testing::ValuesIn(inferCases));

}
