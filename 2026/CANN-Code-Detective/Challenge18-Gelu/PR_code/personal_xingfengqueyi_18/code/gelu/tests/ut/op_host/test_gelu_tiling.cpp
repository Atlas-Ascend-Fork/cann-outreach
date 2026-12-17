#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "gelu_tiling_data.h"

namespace GeluUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Gelu";

struct GeluTestParam {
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

// 以下期望值与 op_host/gelu_tiling.cpp 的实际实现保持一致：
//   测试配置为 64 个 AIV 核、256KB UB（ubBudget = ubSize - 32KB），tilingData 上限 4096 字节
//   expectTilingKey:  fp16 走 GELU_TPL_SCH_MODE_0（0），fp32 走 GELU_TPL_SCH_MODE_1（1）
//   expectTilingData: 按 totalNum / blockFactor / ubFactor 的顺序拼接，每个数值后带一个空格
//   expectWorkspaces: GetWorkspaceSize 写入的 workspace[0] 为 0
static GeluTestParam testCases[] = {
    {"gelu_0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "16384 256 256 ", {0}, 64, 262144, 4096},
    {"gelu_1", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "16384 256 256 ", {0}, 64, 262144, 4096},
    // 非 32B 对齐尾块（1001 元素 = 4004B，尾核只剩 9 元素），验证尾块收敛与对齐切分
    {"gelu_2", {1001}, ge::DT_FLOAT, ge::FORMAT_ND, {1001}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "1001 16 16 ", {0}, 64, 262144, 4096},
    // totalNum 小于核数（只用到 1 个核），验证 blockFactor 向上对齐到 32B/8 元素后仍不超过矩形范围
    {"gelu_3", {3}, ge::DT_FLOAT, ge::FORMAT_ND, {3}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "3 8 8 ", {0}, 64, 262144, 4096},
    // fp16 非对齐尾块（尾核 135 元素 = 270B），覆盖 fp16 模板实例与三维 shape 逐维相乘
    {"gelu_4", {5, 333, 7}, ge::DT_FLOAT16, ge::FORMAT_ND, {5, 333, 7}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "11655 192 192 ", {0}, 64, 262144, 4096},
    // 非法 dtype 应返回 GRAPH_FAILED，验证 dtype 白名单校验
    {"gelu_5", {8, 2048}, ge::DT_DOUBLE, ge::FORMAT_ND, {8, 2048}, ge::DT_DOUBLE, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL, "", {}, 64, 262144, 4096},
};

class GeluTilingTest : public testing::TestWithParam<GeluTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "GeluTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "GeluTilingTest TearDown." << std::endl;
    }
};

struct GeluCompileInfo {} compileInfo;

static void TestOneParamCase(const GeluTestParam &param)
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

TEST_P(GeluTilingTest, tiling_test)
{
    const GeluTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    GeluTilingTests,
    GeluTilingTest,
    testing::ValuesIn(testCases));

}
