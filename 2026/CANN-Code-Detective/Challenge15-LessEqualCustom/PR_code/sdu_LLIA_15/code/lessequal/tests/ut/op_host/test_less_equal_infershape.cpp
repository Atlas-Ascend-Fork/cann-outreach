#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

namespace LessEqualInferUT {
using namespace std;
using namespace ge;
using namespace gert;

static const std::string OP_NAME = "LessEqual";

static void RunInfer(std::initializer_list<int64_t> x1Dims,
                     std::initializer_list<int64_t> x2Dims,
                     ge::graphStatus expectStatus,
                     const std::vector<std::vector<int64_t>>& expectOutputShape)
{
    gert::StorageShape x1Shape = {x1Dims, x1Dims};
    gert::StorageShape x2Shape = {x2Dims, x2Dims};
    gert::StorageShape yShape = {x1Dims, x1Dims};
    std::vector<gert::InfershapeContextPara::TensorDescription> inputs = {
        {x1Shape, ge::DT_FLOAT, ge::FORMAT_ND},
        {x2Shape, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<gert::InfershapeContextPara::TensorDescription> outputs = {
        {yShape, ge::DT_BOOL, ge::FORMAT_ND},
    };
    gert::InfershapeContextPara para(OP_NAME, inputs, outputs, std::vector<gert::InfershapeContextPara::OpAttr>{});
    ExecuteTestCase(para, expectStatus, expectOutputShape);
}

TEST(LessEqualInferShapeTest, shape_match)
{
    RunInfer({8, 2048}, {8, 2048}, ge::GRAPH_SUCCESS, {{8, 2048}});
}

TEST(LessEqualInferShapeTest, shape_mismatch)
{
    // x2 较短时 infershape 必须拒绝，否则 tiling/kernel 按 x1 长度读 x2 会越界
    RunInfer({8, 2048}, {8, 1024}, ge::GRAPH_FAILED, {});
}

TEST(LessEqualInferShapeTest, rank_mismatch)
{
    RunInfer({8, 2048}, {16384}, ge::GRAPH_FAILED, {});
}

} // namespace LessEqualInferUT
