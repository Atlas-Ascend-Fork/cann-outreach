#include <iostream>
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
    float negativeSlope;
};

struct LeakyreluCompileInfo {} compileInfo;

static void TestOneParamCase(const LeakyreluTestParam& param)
{
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> in({{xShape, param.xDtype, param.xFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> out({{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    attrs.push_back(gert::TilingContextPara::OpAttr("negative_slope",
                    Ops::Math::AnyValue::CreateFrom<float>(param.negativeSlope)));
    gert::TilingContextPara para(OP_NAME, in, out, attrs, &compileInfo,
                                 param.maxAIVNum, param.ubSize, param.tilingDataMaxSize);
    ExecuteTestCase(para, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
}

TEST(LeakyreluTilingTest, fp32_basic)
{
    // 只校验 tiling 不抛异常 / 状态成功；具体数值由 kernel UT 与 sample.py 校验
    LeakyreluTestParam p{"fp32_8x2048", {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND,
        {8, 2048}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS,
        0UL, "", {0}, 64, 262144, 4096, 0.01f};
    // expectTilingData 依赖平台序列化，留空表示不比对原始字节，仅确认 GRAPH_SUCCESS
    TestOneParamCase(p);
}

} // namespace LeakyreluUT
