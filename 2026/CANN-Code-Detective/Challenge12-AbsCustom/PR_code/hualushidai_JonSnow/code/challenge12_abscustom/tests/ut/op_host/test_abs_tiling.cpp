#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "abs_tiling_data.h"

namespace AbsUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Abs";

struct AbsTestParam {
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

// 期望值与当前实现保持一致（op_host/abs_tiling.cpp）：
//   expectTilingKey:  float -> ABS_TPL_SCH_MODE_0 -> 0UL；half -> 1UL
//   expectTilingData: tiling 原始内存按 int64_t 逐元素打印（十进制 + 尾随空格）：
//                     {int64_t totalNum=16384, int32_t blockFactor=2048, int32_t ubFactor=2048}
//                     第 2 个 int64 槽位 = blockFactor | (ubFactor << 32) = 2048 + 2048*2^32
//   expectWorkspaces: {0}（算子无需额外 workspace）
static AbsTestParam testCases[] = {
    {"abs_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "16384 8796093024256 ", {0}, 64, 262144, 4096},
};

class AbsTilingTest : public testing::TestWithParam<AbsTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "AbsTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "AbsTilingTest TearDown." << std::endl;
    }
};

struct AbsCompileInfo {} compileInfo;

static void TestOneParamCase(const AbsTestParam &param)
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

TEST_P(AbsTilingTest, tiling_test)
{
    const AbsTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    AbsTilingTests,
    AbsTilingTest,
    testing::ValuesIn(testCases));

}
