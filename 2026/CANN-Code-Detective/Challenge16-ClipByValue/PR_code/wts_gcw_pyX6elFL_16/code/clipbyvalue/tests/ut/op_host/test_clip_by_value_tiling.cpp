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
    std::initializer_list<int64_t> clip_value_minShape;
    ge::DataType clip_value_minDtype;
    ge::Format clip_value_minFormat;
    std::initializer_list<int64_t> clip_value_maxShape;
    ge::DataType clip_value_maxDtype;
    ge::Format clip_value_maxFormat;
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

static ClipByValueTestParam testCases[] = {
    // 64 个可用 AIV 核，分块数限制为 16。
    {"capped_at_16_blocks",
     {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 1024 1024 ", {0}, 64, 262144, 4096},
    // 6 个可用 AIV 核向下取到 4 块，每块分为两次 2048 元素的搬运。
    {"round_down_to_4_blocks",
     {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 4096 2048 ", {0}, 6, 262144, 4096},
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
    gert::StorageShape clip_value_minShape = {param.clip_value_minShape, param.clip_value_minShape};
    gert::StorageShape clip_value_maxShape = {param.clip_value_maxShape, param.clip_value_maxShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat},
        {clip_value_minShape, param.clip_value_minDtype, param.clip_value_minFormat},
        {clip_value_maxShape, param.clip_value_maxDtype, param.clip_value_maxFormat}});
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
