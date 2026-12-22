#include <iostream>
#include <string>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace SiluUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Silu";

struct SiluTestParam {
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

// SiluTilingData 布局：{int64 totalNum, int64 blockFactor}
// 执行器把 raw tiling data 按 int64 逐字转成 "v0 v1 " 的字符串，这里直接按结构体拼同样的串，
// 不再手算位宽，免得结构体一改注释和期望值就对不上。
static std::string ExpectTilingData(int64_t totalNum, int64_t blockFactor)
{
    SiluTilingData data;
    data.totalNum = totalNum;
    data.blockFactor = blockFactor;
    return std::to_string(data.totalNum) + " " + std::to_string(data.blockFactor) + " ";
}

// 8*2048 = 16384，4 核切分，每核 4096 个，32B 对齐后仍是 4096
static SiluTestParam testCases[] = {
    {"silu_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, static_cast<uint64_t>(GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1)), ExpectTilingData(16384, 4096), {0}, 64, 262144, 4096},
    {"silu_1", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, static_cast<uint64_t>(GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0)), ExpectTilingData(16384, 4096), {0}, 64, 262144, 4096},
};

class SiluTilingTest : public testing::TestWithParam<SiluTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "SiluTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "SiluTilingTest TearDown." << std::endl;
    }
};

struct SiluCompileInfo {} compileInfo;

static void TestOneParamCase(const SiluTestParam &param)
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

TEST_P(SiluTilingTest, tiling_test)
{
    const SiluTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    SiluTilingTests,
    SiluTilingTest,
    testing::ValuesIn(testCases));

}
