#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "softmax_tiling_data.h"

namespace SoftmaxUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Softmax";

struct SoftmaxTestParam {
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

// TODO: 以下期望值基于初始模板实现，修改 tiling 逻辑后请更新：
//   expectTilingKey:  参考 op_kernel/softmax_tiling_key.h 和 op_host/softmax_tiling.cpp 中 tilingKey 的逻辑
//   expectTilingData: 参考 op_host/softmax_tiling.cpp 中 TilingData 各字段的赋值
//   expectWorkspaces: 参考 op_host/softmax_tiling.cpp 中 GetWorkspaceSize 的逻辑
static SoftmaxTestParam testCases[] = {
    {"softmax_0", {1024, 1024}, ge::DT_FLOAT16, ge::FORMAT_ND, {1024, 1024}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class SoftmaxTilingTest : public testing::TestWithParam<SoftmaxTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "SoftmaxTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "SoftmaxTilingTest TearDown." << std::endl;
    }
};

struct SoftmaxCompileInfo {} compileInfo;

static void TestOneParamCase(const SoftmaxTestParam &param)
{
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)));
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

TEST_P(SoftmaxTilingTest, tiling_test)
{
    const SoftmaxTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    SoftmaxTilingTests,
    SoftmaxTilingTest,
    testing::ValuesIn(testCases));

}
