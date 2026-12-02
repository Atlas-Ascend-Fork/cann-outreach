#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "sqrt_tiling_data.h"

namespace SqrtUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Sqrt";

struct SqrtTestParam {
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

// 期望值来自 op_host/sqrt_tiling.cpp 的 MakeSqrtTilingPlan 与 tilingKey 选择：
//   key 0 = float16 通用路径，key 1 = float32 通用路径，
//   key 2 = float16 固定 (8, 2048) 入口，key 3 = float32 固定 (8, 2048) 入口。
// TilingData 按 int64 依次为 totalNum / blockFactor / ubFactor。
static SqrtTestParam testCases[] = {
    // 题目形状：8 核，每核 2048 元素，走固定入口。
    {"sqrt_fixed_float32", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 3UL, "16384 2048 2048 ", {0}, 64, 262144, 4096},
    {"sqrt_fixed_float16", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 2UL, "16384 2048 2048 ", {0}, 64, 262144, 4096},
    // 通用路径：单核单块。
    {"sqrt_generic_float32", {1024}, ge::DT_FLOAT, ge::FORMAT_ND, {1024}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "1024 1024 1024 ", {0}, 64, 262144, 4096},
    // 通用路径：标量，blockFactor 取 32B 对齐下限 16。
    {"sqrt_generic_float16", {1}, ge::DT_FLOAT16, ge::FORMAT_ND, {1}, ge::DT_FLOAT16, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "1 16 16 ", {0}, 64, 262144, 4096},
    // 空张量：不分配数据，仍返回成功。
    {"sqrt_empty_float32", {0}, ge::DT_FLOAT, ge::FORMAT_ND, {0}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "0 8 8 ", {0}, 64, 262144, 4096},
};

class SqrtTilingTest : public testing::TestWithParam<SqrtTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "SqrtTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "SqrtTilingTest TearDown." << std::endl;
    }
};

struct SqrtCompileInfo {} compileInfo;

static void TestOneParamCase(const SqrtTestParam &param)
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

TEST_P(SqrtTilingTest, tiling_test)
{
    const SqrtTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    SqrtTilingTests,
    SqrtTilingTest,
    testing::ValuesIn(testCases));

}
