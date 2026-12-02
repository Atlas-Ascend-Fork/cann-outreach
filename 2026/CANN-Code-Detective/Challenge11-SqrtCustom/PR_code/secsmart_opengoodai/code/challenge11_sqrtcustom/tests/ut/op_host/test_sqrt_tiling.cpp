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
    uint64_t expectBlockDim;
};

// 期望值来自 op_host/sqrt_tiling.cpp 的实际计算：
//   usedCore = totalNum < 32768 ? 16 : 20
//   blockFactor = (totalNum / usedCore) 按 dtype 的 32B 元素数对齐（fp32=8，fp16=16）
//   ubFactor    = min(blockFactor, maxUbElems) 按同一粒度对齐
// 期望串格式：tilingData 的每个 int64 值后跟一个空格，即 "totalNum blockFactor ubFactor "
static SqrtTestParam testCases[] = {
    // fp32 基准：16384 元素、16 核，blockFactor = ubFactor = 1024
    {"sqrt_fp32_8x2048", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 1024 1024 ", {0}, 64, 262144, 4096, 16},
    // fp16：同 shape 走 tilingKey=0，按 16 元素（32B）对齐
    {"sqrt_fp16_8x2048", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "16384 1024 1024 ", {0}, 64, 262144, 4096, 16},
    // fp16 奇数倍对齐回归：1000/16=62，按 16 元素对齐为 48；
    // 旧实现按 8 元素对齐得到 56，奇数核 GM 起始地址为 112B，不满足 32B 对齐
    {"sqrt_fp16_odd", {1000}, ge::DT_FLOAT16, ge::FORMAT_ND, {1000}, ge::DT_FLOAT16, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "1000 48 48 ", {0}, 64, 262144, 4096, 16},
    // fp32 同 shape 对照：按 8 元素对齐得到 56，尾核 1000 - 56 * 15 = 160 = 2 * 56 + 48
    {"sqrt_fp32_odd", {1000}, ge::DT_FLOAT, ge::FORMAT_ND, {1000}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "1000 56 56 ", {0}, 64, 262144, 4096, 16},
    // fp32 小输入退化单核：100/16=6，按 8 对齐为 0，blockFactor=100、usedCore=1；ubFactor=100 对齐到 96
    {"sqrt_fp32_100", {100}, ge::DT_FLOAT, ge::FORMAT_ND, {100}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "100 100 96 ", {0}, 64, 262144, 4096, 1},
    // fp16 小输入退化单核：blockFactor=100、usedCore=1；ubFactor=100 对齐到 96（100/16=6，6*16）
    {"sqrt_fp16_100", {100}, ge::DT_FLOAT16, ge::FORMAT_ND, {100}, ge::DT_FLOAT16, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "100 100 96 ", {0}, 64, 262144, 4096, 1},
    // fp32 大块用 20 核：65536/20=3276，按 8 对齐为 3272；maxUbElems=262144/(4*4)=16384，ubFactor=3272
    {"sqrt_fp32_65536", {256, 256}, ge::DT_FLOAT, ge::FORMAT_ND, {256, 256}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "65536 3272 3272 ", {0}, 64, 262144, 4096, 20},
    // fp16 大块用 20 核：blockFactor=3276 按 16 对齐为 3264；maxUbElems=262144/(2*4)=32768，ubFactor=3264
    {"sqrt_fp16_65536", {256, 256}, ge::DT_FLOAT16, ge::FORMAT_ND, {256, 256}, ge::DT_FLOAT16, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "65536 3264 3264 ", {0}, 64, 262144, 4096, 20},
    // 空 tensor：tiling 直接返回失败，kernel 不会启动
    {"sqrt_empty", {0}, ge::DT_FLOAT, ge::FORMAT_ND, {0}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_FAILED, 0UL, "", {}, 64, 262144, 4096, 0},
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

    // ExecuteTestCase 只校验 tilingKey/tilingData/workspace，这里补上 blockDim 校验
    if (param.status == ge::GRAPH_SUCCESS) {
        TilingInfo tilingInfo;
        ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
        EXPECT_EQ(tilingInfo.blockNum, param.expectBlockDim);
    }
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
