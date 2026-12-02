#include <iostream>
#include <gtest/gtest.h>
#include "infershape_case_executor.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "less_equal_tiling_data.h"

namespace LessEqualUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "LessEqual";

struct LessEqualTestParam {
    std::string caseName;
    std::initializer_list<int64_t> x1Shape;
    ge::DataType x1Dtype;
    ge::Format x1Format;
    std::initializer_list<int64_t> x2Shape;
    ge::DataType x2Dtype;
    ge::Format x2Format;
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

static LessEqualTestParam testCases[] = {
    {"Float32", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2048}, ge::DT_BOOL, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 1024 512 ", {0}, 64, 262144, 4096},
    {"Float16", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND,
     {8, 2048}, ge::DT_BOOL, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "16384 1024 512 ", {0}, 64, 262144, 4096},
    {"UnalignedShape", {8, 2047}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2047}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2047}, ge::DT_BOOL, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL, "", {}, 64, 262144, 4096},
    {"DifferentLeftShape", {4, 4096}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2048}, ge::DT_BOOL, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL, "", {}, 64, 262144, 4096},
    {"DifferentRightShape", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 4096}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2048}, ge::DT_BOOL, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL, "", {}, 64, 262144, 4096},
    {"DifferentRank", {16384}, ge::DT_FLOAT, ge::FORMAT_ND, {16384}, ge::DT_FLOAT, ge::FORMAT_ND,
     {16384}, ge::DT_BOOL, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL, "", {}, 64, 262144, 4096},
};

class LessEqualTilingTest : public testing::TestWithParam<LessEqualTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "LessEqualTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "LessEqualTilingTest TearDown." << std::endl;
    }
};

struct LessEqualCompileInfo {} compileInfo;

static void TestOneParamCase(const LessEqualTestParam &param)
{
    gert::StorageShape x1Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape x2Shape = {param.x2Shape, param.x2Shape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{x1Shape, param.x1Dtype, param.x1Format},
        {x2Shape, param.x2Dtype, param.x2Format}});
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

TEST_P(LessEqualTilingTest, tiling_test)
{
    const LessEqualTestParam &param = GetParam();
    TestOneParamCase(param);
}

TEST_P(LessEqualTilingTest, infer_shape_test)
{
    const auto &param = GetParam();
    gert::StorageShape x1Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape x2Shape = {param.x2Shape, param.x2Shape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    gert::InfershapeContextPara context(
        OP_NAME,
        {{x1Shape, param.x1Dtype, param.x1Format}, {x2Shape, param.x2Dtype, param.x2Format}},
        {{yShape, param.yDtype, param.yFormat}});
    if (param.status == ge::GRAPH_SUCCESS) {
        ExecuteTestCase(context, param.status, {{8, 2048}});
    } else {
        ExecuteTestCase(context, param.status);
    }
}

INSTANTIATE_TEST_SUITE_P(
    LessEqualTilingTests,
    LessEqualTilingTest,
    testing::ValuesIn(testCases),
    [](const auto &info) { return info.param.caseName; });

}
