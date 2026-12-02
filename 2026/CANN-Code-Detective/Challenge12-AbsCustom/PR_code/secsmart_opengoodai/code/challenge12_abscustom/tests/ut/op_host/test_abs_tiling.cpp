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
    uint64_t expectBlockDim;
};

// 期望值来自 op_host/abs_tiling.cpp 的实际计算：
//   usedCore    = totalNum < 32768 ? 16 : 20
//   blockFactor = totalNum / usedCore 向下对齐到 8 个元素（两种 dtype 相同）；结果为 0 时退化为单核 blockFactor = totalNum
//   ubFactor    = min(blockFactor, ubSize / (4 * (2 * 2 + 2))) 即上限 10922，再取上限 2048，向下对齐到 32 个元素
// 期望串格式：tilingData 的每个 int64 值后跟一个空格，即 "totalNum blockFactor ubFactor "
static AbsTestParam testCases[] = {
    {"abs_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 1024 1024 ", {0}, 64, 262144, 4096, 16},
    // fp16：同 shape 走 tilingKey=0，blockFactor / ubFactor 与 fp32 相同（对齐粒度不随 dtype 变化）
    {"abs_fp16_8x2048", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "16384 1024 1024 ", {0}, 64, 262144, 4096, 16},
    // fp16 奇数倍：1000/16=62，对齐到 56；ubFactor=56 对齐到 32
    {"abs_fp16_1000", {1000}, ge::DT_FLOAT16, ge::FORMAT_ND, {1000}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "1000 56 32 ", {0}, 64, 262144, 4096, 16},
    // fp16 小输入退化单核：100/16=6，按 8 对齐为 0，blockFactor=100、usedCore=1；ubFactor=100 对齐到 96
    {"abs_fp16_100", {100}, ge::DT_FLOAT16, ge::FORMAT_ND, {100}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "100 100 96 ", {0}, 64, 262144, 4096, 1},
    // fp32 大块用 20 核：65536/20=3276，对齐到 3272；ubFactor 触到 2048 上限
    {"abs_fp32_65536", {256, 256}, ge::DT_FLOAT, ge::FORMAT_ND, {256, 256}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "65536 3272 2048 ", {0}, 64, 262144, 4096, 20},
    // 空 tensor：tiling 直接返回失败，kernel 不会启动
    {"abs_empty", {0}, ge::DT_FLOAT, ge::FORMAT_ND, {0}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL, "", {}, 64, 262144, 4096, 0},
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

    // ExecuteTestCase 只校验 tilingKey/tilingData/workspace，这里补上 blockDim 校验
    if (param.status == ge::GRAPH_SUCCESS) {
        TilingInfo tilingInfo;
        ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
        EXPECT_EQ(tilingInfo.blockNum, param.expectBlockDim);
    }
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
