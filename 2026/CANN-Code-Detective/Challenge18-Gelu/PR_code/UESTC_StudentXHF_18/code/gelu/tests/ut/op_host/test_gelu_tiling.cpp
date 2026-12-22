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

// Serialized tiling data: total elements, elements per core, elements per UB tile.
static GeluTestParam testCases[] = {
    {"fp32", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 1024 512 ", {0}, 64, 262144, 4096},
    {"fp16", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "16384 1024 512 ", {0}, 64, 262144, 4096},
    {"fp32_small_ub", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 4096 256 ", {0}, 4, 8192, 4096},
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
