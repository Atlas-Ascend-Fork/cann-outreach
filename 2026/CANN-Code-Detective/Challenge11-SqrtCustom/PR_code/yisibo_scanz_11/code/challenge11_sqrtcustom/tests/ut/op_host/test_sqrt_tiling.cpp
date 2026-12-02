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

// 期望值与 op_host/sqrt_tiling.cpp 的实现逐字段对应（raw tiling data 按 int64 序列化）：
//   SqrtTilingData = { uint64 totalLength; uint64 blockFactor; uint64 tileLength; }
//   tilingKey：fp16 → GET_TPL_TILING_KEY(SCH_MODE_0)=0，fp32 → SCH_MODE_1=1
//   (8,2048)=16384：SMALL（≤128K）→ minPerCore=2048 → blocks=ceil(16384/2048)=8，
//                   blockFactor=CeilAlign(2048,32B个数)=2048，usedCore=8，
//                   tileLength=min(TILE_TARGET_SMALL=2048,2048,8192)=2048 → "16384 2048 2048 "（fp32/fp16 同分核）
//   (500,2)=1000：blocks=1 → fp32 blockFactor=CeilAlign(1000,8)=1000，tile=min(2048,1000)=1000 → "1000 1000 1000 "
//   (65536,4)=262144：LARGE（>128K）→ minPerCore=4096 → blocks=ceil(262144/4096)=64（=maxAIVNum），
//                     blockFactor=CeilAlign(4096,8)=4096，tile=min(TILE_TARGET_LARGE=16384,4096,8192)=4096
//                     → "262144 4096 4096 "（TILE_TARGET_LARGE > MAX_TILE_LENGTH 被 host 夹取到 8192 上限内）
//   {100}：blocks=1 → fp32 blockFactor=CeilAlign(100,8)=104，tile=104 → "100 104 104 "；
//                    fp16 blockFactor=CeilAlign(100,16)=112，tile=112 → "100 112 112 "
//   {1} fp16 标量兜底：blockFactor=CeilAlign(1,16)=16，tile=16 → "1 16 16 "
static SqrtTestParam testCases[] = {
    {"sqrt_fp32_8x2048", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 2048 2048 ", {0}, 64, 262144, 4096},
    {"sqrt_fp16_8x2048", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "16384 2048 2048 ", {0}, 64, 262144, 4096},
    {"sqrt_fp32_500x2", {500, 2}, ge::DT_FLOAT, ge::FORMAT_ND, {500, 2}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "1000 1000 1000 ", {0}, 64, 262144, 4096},
    {"sqrt_fp32_large_65536x4", {65536, 4}, ge::DT_FLOAT, ge::FORMAT_ND, {65536, 4}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "262144 4096 4096 ", {0}, 64, 262144, 4096},
    {"sqrt_fp32_elem100", {100}, ge::DT_FLOAT, ge::FORMAT_ND, {100}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "100 104 104 ", {0}, 64, 262144, 4096},
    {"sqrt_fp16_elem100", {100}, ge::DT_FLOAT16, ge::FORMAT_ND, {100}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "100 112 112 ", {0}, 64, 262144, 4096},
    {"sqrt_fp16_elem1", {1}, ge::DT_FLOAT16, ge::FORMAT_ND, {1}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "1 16 16 ", {0}, 64, 262144, 4096},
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
