#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "less_equal_tiling_data.h"

namespace LessEqualUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "LessEqual";

struct LessEqualTestParam {
    std::string caseName;
    std::initializer_list<int64_t> x1Shape;
    ge::DataType x1Dtype;
    ge::Format x1Format;
    std::initializer_list<int64_t> x2Shape;
    ge::DataType x2Dtype;
    ge::Format x2Format;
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

// tilingData 内存布局（按 int64 逐字比对）：两个 int64_t 字段 {totalLength, tileNum}
// 期望字符串 "16384 8 " 即 totalLength=16384、tileNum=8（每个字段后带一个空格）。
// tilingKey：DT_X=float -> 0，DT_X=float16 -> 1（见 ASCENDC_TPL_DATATYPE_DECL 顺序）。
static LessEqualTestParam testCases[] = {
    {"less_equal_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_BOOL, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "16384 8 ", {0}, 64, 262144, 4096},
    {"less_equal_1", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_BOOL, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 8 ", {0}, 64, 262144, 4096},
    // 非对齐长度 tiling 数据原样下传，kernel 侧按剩余长度收尾
    {"less_equal_unaligned", {1, 100}, ge::DT_FLOAT16, ge::FORMAT_ND, {1, 100}, ge::DT_FLOAT16, ge::FORMAT_ND, {1, 100}, ge::DT_BOOL, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "100 8 ", {0}, 64, 262144, 4096},
    // x2 形状与 x1 不一致必须返回 GRAPH_FAILED，防止 kernel 越界读短 x2
    {"less_equal_x2_shape_mismatch", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 1024}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_BOOL, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL, "", {0}, 64, 262144, 4096},
    {"less_equal_x2_rank_mismatch", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {16384}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_BOOL, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL, "", {0}, 64, 262144, 4096},
};

class LessEqualTilingTest : public testing::TestWithParam<LessEqualTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "LessEqualTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "LessEqualTilingTest TearDown." << std::endl;
    }
};

struct LessEqualCompileInfo {} compileInfo;

static void TestOneParamCase(const LessEqualTestParam &param)
{
    gert::StorageShape x1Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape x2Shape = {param.x2Shape, param.x2Shape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{x1Shape, param.x1Dtype, param.x1Format},
         {x2Shape, param.x2Dtype, param.x2Format}});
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

TEST_P(LessEqualTilingTest, tiling_test)
{
    const LessEqualTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    LessEqualTilingTests,
    LessEqualTilingTest,
    testing::ValuesIn(testCases));

}
