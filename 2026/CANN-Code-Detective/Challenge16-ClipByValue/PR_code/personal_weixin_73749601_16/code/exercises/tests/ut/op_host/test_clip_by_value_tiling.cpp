#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "clip_by_value_tiling_data.h"

namespace ClipByValueUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "ClipByValue";

struct ClipByValueTestParam {
    std::string caseName;
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    ge::Format xFormat;
    std::initializer_list<int64_t> minShape;
    ge::DataType minDtype;
    ge::Format minFormat;
    std::initializer_list<int64_t> maxShape;
    ge::DataType maxDtype;
    ge::Format maxFormat;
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

// 期望值基于初始模板实现，tiling 逻辑更新后请按
// op_kernel/clip_by_value_tiling_data.h 字段与 op_host/clip_by_value_tiling.cpp 赋值核对
static ClipByValueTestParam testCases[] = {
    {"clip_by_value_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class ClipByValueTilingTest : public testing::TestWithParam<ClipByValueTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "ClipByValueTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "ClipByValueTilingTest TearDown." << std::endl;
    }
};

struct ClipByValueCompileInfo {} compileInfo;

static void TestOneParamCase(const ClipByValueTestParam &param)
{
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape minShape = {param.minShape, param.minShape};
    gert::StorageShape maxShape = {param.maxShape, param.maxShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat},
         {minShape, param.minDtype, param.minFormat},
         {maxShape, param.maxDtype, param.maxFormat}});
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

TEST_P(ClipByValueTilingTest, tiling_test)
{
    const ClipByValueTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    ClipByValueTilingTests,
    ClipByValueTilingTest,
    testing::ValuesIn(testCases));

}
