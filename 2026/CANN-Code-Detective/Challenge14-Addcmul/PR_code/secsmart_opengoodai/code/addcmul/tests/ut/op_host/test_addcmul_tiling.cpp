#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "addcmul_tiling_data.h"

namespace AddcmulUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Addcmul";

struct AddcmulTestParam {
    std::string caseName;
    std::initializer_list<int64_t> inputShape;
    ge::DataType inputDtype;
    ge::Format inputFormat;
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
    uint64_t expectBlockDim;
    bool hasValue;   // 是否携带 value 属性；不带时 tiling 取缺省值 1.0
    float value;
};

// 期望值来自 op_host/addcmul_tiling.cpp 的实际计算：
//   usedCore    = totalNum < 32768 ? 16 : 20
//   blockFactor = totalNum / usedCore 向下对齐到 8 个元素（两种 dtype 相同）；结果为 0 时退化为单核 blockFactor = totalNum
//   ubFactor    = min(blockFactor, ubSize / (4 * (4 * 2 + 2))) 即上限 6553，向下对齐到 32 个元素
//   value       = 属性 value（缺省 1.0），经 tilingData 下发
// 期望串格式：tilingData 的每个 int64 值后跟一个空格。AddcmulTilingData 占 4 个 int64 宽度，
// 第 4 个是 value 的 float 位模式（低 32 位，高 32 位为结构体 padding，为 0）：
//   "totalNum blockFactor ubFactor <value 位模式>"
//   0.5f = 0x3F000000 = 1056964608，1.0f = 0x3F800000 = 1065353216，-2.5f = 0xC0200000 = 3223322624
static AddcmulTestParam testCases[] = {
    {"addcmul_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 1024 1024 1056964608 ", {0}, 64, 262144, 4096, 16, true, 0.5f},
    // fp16：同 shape 走 tilingKey=0，blockFactor / ubFactor 与 fp32 相同（对齐粒度不随 dtype 变化）
    {"addcmul_fp16_8x2048", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "16384 1024 1024 1056964608 ", {0}, 64, 262144, 4096, 16, true, 0.5f},
    // fp16 奇数倍：1000/16=62，对齐到 56；ubFactor=56 对齐到 32
    {"addcmul_fp16_1000", {1000}, ge::DT_FLOAT16, ge::FORMAT_ND, {1000}, ge::DT_FLOAT16, ge::FORMAT_ND, {1000}, ge::DT_FLOAT16, ge::FORMAT_ND, {1000}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "1000 56 32 1056964608 ", {0}, 64, 262144, 4096, 16, true, 0.5f},
    // fp16 小输入退化单核：100/16=6，按 8 对齐为 0，blockFactor=100、usedCore=1；ubFactor=100 对齐到 96
    {"addcmul_fp16_100", {100}, ge::DT_FLOAT16, ge::FORMAT_ND, {100}, ge::DT_FLOAT16, ge::FORMAT_ND, {100}, ge::DT_FLOAT16, ge::FORMAT_ND, {100}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "100 100 96 1056964608 ", {0}, 64, 262144, 4096, 1, true, 0.5f},
    // fp32 大块用 20 核：65536/20=3276，对齐到 3272；ubFactor=min(3272, 6553)=3272，对齐到 3264
    {"addcmul_fp32_65536", {256, 256}, ge::DT_FLOAT, ge::FORMAT_ND, {256, 256}, ge::DT_FLOAT, ge::FORMAT_ND, {256, 256}, ge::DT_FLOAT, ge::FORMAT_ND, {256, 256}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "65536 3272 3264 1056964608 ", {0}, 64, 262144, 4096, 20, true, 0.5f},
    // 不带 value 属性：tiling 取缺省值 1.0
    {"addcmul_value_default", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 1024 1024 1065353216 ", {0}, 64, 262144, 4096, 16, false, 1.0f},
    // value 为负数
    {"addcmul_value_neg", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 1024 1024 3223322624 ", {0}, 64, 262144, 4096, 16, true, -2.5f},
    // 空 tensor：tiling 直接返回失败，kernel 不会启动
    {"addcmul_empty", {0}, ge::DT_FLOAT, ge::FORMAT_ND, {0}, ge::DT_FLOAT, ge::FORMAT_ND, {0}, ge::DT_FLOAT, ge::FORMAT_ND, {0}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL, "", {}, 64, 262144, 4096, 0, true, 0.5f},
};

class AddcmulTilingTest : public testing::TestWithParam<AddcmulTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "AddcmulTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "AddcmulTilingTest TearDown." << std::endl;
    }
};

struct AddcmulCompileInfo {} compileInfo;

static void TestOneParamCase(const AddcmulTestParam &param)
{
    gert::StorageShape inputShape = {param.inputShape, param.inputShape};
    gert::StorageShape x1Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape x2Shape = {param.x2Shape, param.x2Shape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{inputShape, param.inputDtype, param.inputFormat},
        {x1Shape, param.x1Dtype, param.x1Format},
        {x2Shape, param.x2Dtype, param.x2Format}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    if (param.hasValue) {
        attrs_.push_back(gert::TilingContextPara::OpAttr("value", Ops::Math::AnyValue::CreateFrom<float>(param.value)));
    }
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

TEST_P(AddcmulTilingTest, tiling_test)
{
    const AddcmulTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    AddcmulTilingTests,
    AddcmulTilingTest,
    testing::ValuesIn(testCases));

}
