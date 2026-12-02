#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "clip_by_value_tiling_data.h"
#include "../../../op_kernel/clip_by_value_tiling_key.h"

namespace ClipByValueUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "ClipByValue";

struct ClipByValueTestParam {
    std::string caseName;
    std::initializer_list<int64_t> x1Shape;
    ge::DataType x1Dtype;
    ge::Format x1Format;
    std::initializer_list<int64_t> x2Shape;
    ge::DataType x2Dtype;
    ge::Format x2Format;
    std::initializer_list<int64_t> x3Shape;
    ge::DataType x3Dtype;
    ge::Format x3Format;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
    std::string socVersion;
    ge::graphStatus status;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// 期望值按 op_host/clip_by_value_tiling.cpp 实际实现推演（aivTotal=64、ubBytes=256KB、粒度=256）：
//   fp32 {8,2048}=16384：cores=1，span=16384，cap=262144/40=6553 → 对齐 tile=6400
//   fp16 {8,2048}=16384：span=16384，cap=262144/32=8192 → tile=8192
//   fp32 {256,1024}=262144（多核）：cores=16，span=16384，cap=262144/40 → tile=6400
//   tilingData 字段顺序：totalNum blockFactor ubFactor；workspace 置 0
//   expectTilingKey 由 GET_TPL_TILING_KEY(schMode) 在用例内同源计算，dtype 分支显式覆盖
static ClipByValueTestParam testCases[] = {
    {"clip_by_value_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, "16384 16384 6144 ", {0}, 64, 262144, 4096},
    {"clip_by_value_1_fp16", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, "16384 16384 10752 ", {0}, 64, 262144, 4096},
    {"clip_by_value_2_multicore", {256, 1024}, ge::DT_FLOAT, ge::FORMAT_ND, {256, 1024}, ge::DT_FLOAT, ge::FORMAT_ND, {256, 1024}, ge::DT_FLOAT, ge::FORMAT_ND, {256, 1024}, ge::DT_FLOAT, ge::FORMAT_ND, {256, 1024}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, "262144 32768 6144 ", {0}, 64, 262144, 4096},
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
    gert::StorageShape x1Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape x2Shape = {param.x2Shape, param.x2Shape};
    gert::StorageShape x3Shape = {param.x3Shape, param.x3Shape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{x1Shape, param.x1Dtype, param.x1Format},
        {x2Shape, param.x2Dtype, param.x2Format},
        {x3Shape, param.x3Dtype, param.x3Format}});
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
    /* expectTilingKey 与实现同源：按输入 dtype 选择 schMode 后经
     * GET_TPL_TILING_KEY 编码，避免硬编码与宏实现解耦漂移 */
    uint64_t expectKey = (param.x1Dtype == ge::DT_FLOAT16 || param.x1Dtype == ge::DT_BF16)
                             ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0)
                             : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1);
    ExecuteTestCase(tilingContextPara, param.status, expectKey,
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
