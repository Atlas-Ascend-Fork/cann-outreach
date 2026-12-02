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
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    ge::Format xFormat;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
    float value; // 属性：乘积缩放系数
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// tilingData 内存布局（按 int64 逐字比对）：{uint64 totalLength, uint32 tileNum, float value}
// word0 = totalLength = 16384
// word1 = tileNum | (value 的 IEEE754 位模式 << 32)：1.0f = 0x3F800000 = 1065353216，
//         0.5f = 0x3F000000 = 1056964608 —— 两个用例 value 不同，覆盖属性下发路径
static AddcmulTestParam testCases[] = {
    {"addcmul_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, 1.0f, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "16384 4575657221408423944 ", {0}, 64, 262144, 4096},
    {"addcmul_1", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, 0.5f, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "16384 4539628424389459976 ", {0}, 64, 262144, 4096},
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
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat},
         {xShape, param.xDtype, param.xFormat},
         {xShape, param.xDtype, param.xFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    // 注入属性 value（三输入算子 + 属性 value，Tiling 内经 GetAttrPointer<float>(0) 读取）
    std::vector<gert::TilingContextPara::OpAttr> attrs_ = {
        gert::TilingContextPara::OpAttr("value", Ops::Math::AnyValue::CreateFrom<float>(param.value))
    };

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
