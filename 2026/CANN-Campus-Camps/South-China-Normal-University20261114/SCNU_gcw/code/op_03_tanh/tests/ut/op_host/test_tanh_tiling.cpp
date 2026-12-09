#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "tanh_tiling_data.h"

namespace TanhUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Tanh";

struct TanhTestParam {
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

// 期望值按 op_host/tanh_tiling.cpp 的实际计算填写（case {8, 2048} fp32）：
//   n = 16384；tiles = ceil(16384 / 1024) = 16；
//   cores = min(coreNum=64, 8, tiles) = 8；tilesPerCore = ceil(16 / 8) = 2；
//   blockFactor = 2 * 1024 = 2048；ubFactor = 1024；
//   fp32 -> TANH_TPL_SCH_MODE_1 -> tilingKey = 1；workspace 固定为 0。
static TanhTestParam testCases[] = {
    {"tanh_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 2048 1024 ", {0}, 64, 262144, 4096},
};

class TanhTilingTest : public testing::TestWithParam<TanhTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "TanhTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "TanhTilingTest TearDown." << std::endl;
    }
};

struct TanhCompileInfo {} compileInfo;

static void TestOneParamCase(const TanhTestParam &param)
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

TEST_P(TanhTilingTest, tiling_test)
{
    const TanhTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    TanhTilingTests,
    TanhTilingTest,
    testing::ValuesIn(testCases));

}
