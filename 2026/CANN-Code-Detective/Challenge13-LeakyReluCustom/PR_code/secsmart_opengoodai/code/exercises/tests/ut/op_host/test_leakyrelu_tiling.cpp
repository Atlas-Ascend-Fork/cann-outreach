#include <iostream>
#include <sstream>
#include <cstring>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "leakyrelu_tiling_data.h"

namespace LeakyreluUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Leakyrelu";

struct LeakyreluTestParam {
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
    float negativeSlope;  // 下发给属性的 negative_slope
    bool withSlopeAttr;   // false 表示不下发 negative_slope（走 tiling 里的缺省值）
};

// 公共执行器（common/tiling_case_executor.cpp）把 raw tiling data 当成 int64 数组逐个转十进制后整串比对。
// LeakyreluTilingData = {int64_t totalNum; int64_t blockFactor; int64_t ubFactor; float negativeSlope;}
// sizeof = 32（float 后面跟 4 字节结构体填充），所以比对串固定是 4 个数：
//   第 1~3 个是 totalNum / blockFactor / ubFactor；
//   第 4 个的低 32 位是 negative_slope 的 IEEE-754 位模式，高 32 位是填充（执行器的 tiling 缓冲区清零，为 0）。
// 这里只把最后这个“float 位模式 -> 十进制”的机械换算交给代码，前三个数在各用例里按 tiling 逻辑手工推导。
static std::string ExpectTilingData(int64_t totalNum, int64_t blockFactor, int64_t ubFactor, float negativeSlope)
{
    uint32_t slopeBits = 0;
    memcpy(&slopeBits, &negativeSlope, sizeof(slopeBits));
    ostringstream oss;
    oss << totalNum << " " << blockFactor << " " << ubFactor << " " << static_cast<int64_t>(slopeBits) << " ";
    return oss.str();
}

// 期望值按 op_host/leakyrelu_tiling.cpp 的实际 tiling 逐项推导（推导式如下，取值已在实跑中逐个印证）：
//   totalNum      = shape 各维相乘；totalNum <= 0 时直接返回 GRAPH_FAILED
//   usedCore      = totalNum < 2 ? totalNum : 2            （CORE_NUM = 2）
//   blockFactor   = floor(totalNum / usedCore)，再向下对齐到 8 个元素；
//                   结果 <= 0 时改为 blockFactor = totalNum、usedCore = 1
//   ubFactor      = min(blockFactor, floor(ubSize / 28))，上限 2048，再向下对齐到 32 个元素；
//                   结果 <= 0 时取 32   （28 = TYPE_SIZE(4) * (2 * QUE_BUFFER_NUM(2) + TMP_TENSOR_NUM(3))）
//   negativeSlope = 属性 negative_slope 原样下发；属性不存在时取 0.01
//   expectTilingKey : float16 -> 0（LEAKYRELU_TPL_SCH_MODE_0），float -> 1（LEAKYRELU_TPL_SCH_MODE_1）
//   expectWorkspaces: 固定 {0}（WS_SYS_SIZE = 0）
// 末列三个平台参数为 maxAIVNum / ubSize / tilingDataMaxSize；tiling 不依赖 AIV 核数，ubSize 只在很小
// （< 2048 * 28 字节）时才影响 ubFactor。
static LeakyreluTestParam testCases[] = {
    // ---- 基准形状 (8, 2048)：totalNum = 16384，blockFactor = 16384 / 2 = 8192，
    //      ubFactor = min(8192, 262144 / 28 = 9362) = 8192 -> 上限 2048；两种 dtype 的 tiling data 相同，只有 tilingKey 不同
    {"leakyrelu_float_8x2048_slope0.01", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT,
        ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, ExpectTilingData(16384, 8192, 2048, 0.01f), {0}, 64,
        262144, 4096, 0.01f, true},
    {"leakyrelu_float16_8x2048_slope0.01", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16,
        ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, ExpectTilingData(16384, 8192, 2048, 0.01f), {0}, 64,
        262144, 4096, 0.01f, true},
    // ---- 属性透传：negative_slope 不做任何加工，大于 1 / 等于 0 / 为负 时原样写进 tilingData
    {"leakyrelu_float_8x2048_slope2", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT,
        ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, ExpectTilingData(16384, 8192, 2048, 2.0f), {0}, 64,
        262144, 4096, 2.0f, true},
    {"leakyrelu_float16_8x2048_slope10", {8, 2048}, ge::DT_FLOAT16, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT16,
        ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, ExpectTilingData(16384, 8192, 2048, 10.0f), {0}, 64,
        262144, 4096, 10.0f, true},
    {"leakyrelu_float_8x2048_slope0", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT,
        ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, ExpectTilingData(16384, 8192, 2048, 0.0f), {0}, 64,
        262144, 4096, 0.0f, true},
    {"leakyrelu_float_8x2048_slope-0.5", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT,
        ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, ExpectTilingData(16384, 8192, 2048, -0.5f), {0}, 64,
        262144, 4096, -0.5f, true},
    // ---- 不下发属性：tiling 取缺省值 0.01
    {"leakyrelu_float_8x2048_noattr", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT,
        ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, ExpectTilingData(16384, 8192, 2048, 0.01f), {0}, 64,
        262144, 4096, 0.01f, false},
    // ---- blockFactor 的 8 元素对齐：16383 / 2 = 8191 -> 8184；ubFactor = min(8184, 9362) -> 上限 2048
    {"leakyrelu_float_16383_slope0.01", {16383}, ge::DT_FLOAT, ge::FORMAT_ND, {16383}, ge::DT_FLOAT,
        ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, ExpectTilingData(16383, 8184, 2048, 0.01f), {0}, 64,
        262144, 4096, 0.01f, true},
    // ---- blockFactor 不到上限：2049 / 2 = 1024，ubFactor = min(1024, 9362) = 1024（已是 32 的倍数）
    {"leakyrelu_float_2049_slope0.01", {2049}, ge::DT_FLOAT, ge::FORMAT_ND, {2049}, ge::DT_FLOAT,
        ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, ExpectTilingData(2049, 1024, 1024, 0.01f), {0}, 64,
        262144, 4096, 0.01f, true},
    // ---- 大 shape：65537 / 2 = 32768；ubFactor = min(32768, 9362) -> 上限 2048
    {"leakyrelu_float_65537_slope0.01", {65537}, ge::DT_FLOAT, ge::FORMAT_ND, {65537}, ge::DT_FLOAT,
        ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, ExpectTilingData(65537, 32768, 2048, 0.01f), {0}, 64,
        262144, 4096, 0.01f, true},
    // ---- 多维、非 2 的幂：2 * 3 * 5 * 7 = 210，210 / 2 = 105 -> 104（8 元素对齐），ubFactor = 104 -> 96（32 元素对齐）
    {"leakyrelu_float16_2x3x5x7_slope0.01", {2, 3, 5, 7}, ge::DT_FLOAT16, ge::FORMAT_ND, {2, 3, 5, 7},
        ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, ExpectTilingData(210, 104, 96, 0.01f),
        {0}, 64, 262144, 4096, 0.01f, true},
    // ---- 小 shape：blockFactor 向下对齐到 8 后为 0 -> blockFactor = totalNum、usedCore = 1；ubFactor 取下限 32
    {"leakyrelu_float16_1_slope0.01", {1}, ge::DT_FLOAT16, ge::FORMAT_ND, {1}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend910B", ge::GRAPH_SUCCESS, 0UL, ExpectTilingData(1, 1, 32, 0.01f), {0}, 64, 262144, 4096, 0.01f, true},
    // ---- 小 shape：16 / 2 = 8（> 0，仍用 2 核）；ubFactor = 8 -> 对齐到 32 后为 0 -> 取 32
    {"leakyrelu_float16_16_slope2", {16}, ge::DT_FLOAT16, ge::FORMAT_ND, {16}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend910B", ge::GRAPH_SUCCESS, 0UL, ExpectTilingData(16, 8, 32, 2.0f), {0}, 64, 262144, 4096, 2.0f, true},
    // ---- 小 shape但已对齐：128 / 2 = 64，ubFactor = min(64, 9362) = 64
    {"leakyrelu_float_128_slope0.01", {128}, ge::DT_FLOAT, ge::FORMAT_ND, {128}, ge::DT_FLOAT, ge::FORMAT_ND,
        "Ascend910B", ge::GRAPH_SUCCESS, 1UL, ExpectTilingData(128, 64, 64, 0.01f), {0}, 64, 262144, 4096, 0.01f,
        true},
    // ---- UB 容量参与 ubFactor：ubSize = 57343 时 maxUbElems = 57343 / 28 = 2047，
    //      ubFactor = min(8192, 2047) = 2047 -> 向下对齐到 32 -> 2016
    {"leakyrelu_float_8x2048_smallub", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT,
        ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, ExpectTilingData(16384, 8192, 2016, 0.01f), {0}, 64,
        57343, 4096, 0.01f, true},
    // ---- 换成真机的平台参数（192KB UB、8 个 AIV 核）不改变结果：tiling 固定用 2 核，
    //      maxUbElems = 196608 / 28 = 7021，ubFactor = min(8192, 7021) -> 上限 2048，与基准用例一致
    {"leakyrelu_float_8x2048_realplat", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, {8, 2048}, ge::DT_FLOAT,
        ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, ExpectTilingData(16384, 8192, 2048, 0.01f), {0}, 8,
        196608, 4096, 0.01f, true},
    // ---- 空 tensor：totalNum = 0，tiling 返回 GRAPH_FAILED（不再比对 tilingKey / tilingData / workspace）
    {"leakyrelu_float_empty", {3, 0}, ge::DT_FLOAT, ge::FORMAT_ND, {3, 0}, ge::DT_FLOAT, ge::FORMAT_ND,
        "Ascend910B", ge::GRAPH_FAILED, 1UL, "", {0}, 64, 262144, 4096, 0.01f, true},
};

class LeakyreluTilingTest : public testing::TestWithParam<LeakyreluTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "LeakyreluTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "LeakyreluTilingTest TearDown." << std::endl;
    }
};

struct LeakyreluCompileInfo {} compileInfo;

static void TestOneParamCase(const LeakyreluTestParam &param)
{
    SCOPED_TRACE(param.caseName);
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    if (param.withSlopeAttr) {
        attrs_.push_back(gert::TilingContextPara::OpAttr("negative_slope",
            Ops::Math::AnyValue::CreateFrom<float>(param.negativeSlope)));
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
}

TEST_P(LeakyreluTilingTest, tiling_test)
{
    const LeakyreluTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    LeakyreluTilingTests,
    LeakyreluTilingTest,
    testing::ValuesIn(testCases));

}
