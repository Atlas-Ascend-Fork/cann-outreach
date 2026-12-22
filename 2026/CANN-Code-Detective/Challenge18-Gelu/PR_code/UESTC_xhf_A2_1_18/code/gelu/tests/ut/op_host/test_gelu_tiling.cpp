#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "gelu_tiling_data.h"

namespace GeluUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Gelu";

struct GeluTestParam {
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

static GeluTestParam testCases[] = {
    // 64 available AIV cores, with the launch deliberately capped at 32.
    {"gelu_fp32", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048},
     ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 512 512 ", {0},
     64, 262144, 4096},
    {"gelu_fp16", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048},
     ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "16384 512 512 ", {0},
     32, 262144, 4096},
    // The smaller UB leaves a final tile of 8 float32 elements (32 bytes).
    {"gelu_aligned_tail", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048},
     ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 512 72 ", {0},
     32, 7168, 4096},
};

class GeluTilingTest : public testing::TestWithParam<GeluTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "GeluTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "GeluTilingTest TearDown." << std::endl;
    }
};

struct GeluCompileInfo {} compileInfo;

static void TestOneParamCase(const GeluTestParam &param)
{
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;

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

TEST_P(GeluTilingTest, tiling_test)
{
    const GeluTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    GeluTilingTests,
    GeluTilingTest,
    testing::ValuesIn(testCases));

}
