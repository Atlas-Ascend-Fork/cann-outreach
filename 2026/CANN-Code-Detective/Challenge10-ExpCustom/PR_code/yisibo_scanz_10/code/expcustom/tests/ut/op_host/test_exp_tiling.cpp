#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "exp_tiling_data.h"

namespace ExpUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Exp";

struct ExpTestParam {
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

// 期望值与 op_host/exp_tiling.cpp 的 MakeExpTilingPlan 一致：
//   固定路径 (8,2048)：blocks=8, blockFactor=2048, ubFactor=2048, blockDim=8, key 2(fp16)/3(fp32)
//   通用路径：每核至少 2048 元素、blockFactor 按 32B 对齐、ubFactor=min(blockFactor, tileCapacity)
//   tilingData 序列化为 int64 串："totalNum blockFactor ubFactor "
static ExpTestParam testCases[] = {
    // 固定 8核x2048：fp32
    {"exp_fp32_fixed_8x2048", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 3UL, "16384 2048 2048 ", {0}, 64, 262144, 4096},
    // 固定 8核x2048：fp16
    {"exp_fp16_fixed_8x2048", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 2UL, "16384 2048 2048 ", {0}, 64, 262144, 4096},
    // 通用：10000 元素 fp32 -> blocks=5, perCore=2000(已对齐), blockDim=5, ubFactor=2000
    {"exp_fp32_generic_100x100", {100, 100}, ge::DT_FLOAT, ge::FORMAT_ND, {100, 100}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "10000 2000 2000 ", {0}, 64, 262144, 4096},
    // 通用：91 元素 fp16 -> blocks=1, perCore=91 -> 对齐 16 -> 96, blockDim=1, ubFactor=96
    {"exp_fp16_generic_7x13", {7, 13}, ge::DT_FLOAT16, ge::FORMAT_ND, {7, 13}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "91 96 96 ", {0}, 64, 262144, 4096},
    // 空张量 fp32 -> blocks=1, blockFactor=8(对齐基数), blockDim=1, ubFactor=8
    {"exp_fp32_empty", {0}, ge::DT_FLOAT, ge::FORMAT_ND, {0}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "0 8 8 ", {0}, 64, 262144, 4096},
};

class ExpTilingTest : public testing::TestWithParam<ExpTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "ExpTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "ExpTilingTest TearDown." << std::endl;
    }
};

struct ExpCompileInfo {} compileInfo;

static void TestOneParamCase(const ExpTestParam &param)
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

TEST_P(ExpTilingTest, tiling_test)
{
    const ExpTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    ExpTilingTests,
    ExpTilingTest,
    testing::ValuesIn(testCases));

}
