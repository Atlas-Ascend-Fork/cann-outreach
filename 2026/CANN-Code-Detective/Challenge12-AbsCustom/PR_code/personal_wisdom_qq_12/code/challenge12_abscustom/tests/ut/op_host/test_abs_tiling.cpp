#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "abs_tiling_data.h"
#include "../../../op_kernel/abs_tiling_key.h"

namespace AbsUT {
using namespace std;
using namespace ge;
using namespace gert;
static const string OP_NAME = "Abs";

struct AbsCaseSpec {
    string tag;
    initializer_list<int64_t> dims;
    DataType dtype;
    Format fmt;
    string soc;
    graphStatus expect;
    string expectRaw;        /* tilingData 按 int64 逐字的期望串 */
    vector<size_t> ws;
    uint64_t aivTotal;
    uint64_t ubBytes;
    uint64_t rawCap;
};

/*
 * 期望值推演（aivTotal=64、ubBytes=256KB、粒度=64B）：
 *   fp32 {2048,12}=24576：cores=1，span=24576（/16 整除），cap=4096 → tile=4096
 *         word1 = 24576 | (4096<<32) = 17592186068992
 *   fp16 {1024,20}=20480：cores=1，span=20480（/32 整除），cap=8192 → tile=8192
 *         word1 = 20480 | (8192<<32) = 35184372109312
 * 期望 tilingKey 由 GET_TPL_TILING_KEY(dtype) 与实现同源计算。
 */
static AbsCaseSpec cases[] = {
    {"wq_abs_f32", {2048, 12}, DT_FLOAT, FORMAT_ND, "Ascend910B", GRAPH_SUCCESS, "24576 17592186068992 ", {0}, 64, 262144, 4096},
    {"wq_abs_f16", {1024, 20}, DT_FLOAT16, FORMAT_ND, "Ascend910B", GRAPH_SUCCESS, "20480 35184372109312 ", {0}, 64, 262144, 4096},
};

class AbsTilingSuite : public testing::TestWithParam<AbsCaseSpec> {
protected:
    static void SetUpTestCase() { cout << "[AbsUT] host tiling suite start" << endl; }
    static void TearDownTestCase() { cout << "[AbsUT] host tiling suite done" << endl; }
};

struct AbsHostTag {} hostTag;

void DriveOneCase(const AbsCaseSpec& spec)
{
    StorageShape xShape = {spec.dims, spec.dims};
    StorageShape yShape = {spec.dims, spec.dims};
    vector<gert::TilingContextPara::TensorDescription> ins({{xShape, spec.dtype, spec.fmt}});
    vector<gert::TilingContextPara::TensorDescription> outs({{yShape, spec.dtype, spec.fmt}});
    vector<gert::TilingContextPara::OpAttr> noAttrs;

    gert::TilingContextPara para(OP_NAME, ins, outs, noAttrs, &hostTag,
                                 spec.aivTotal, spec.ubBytes, spec.rawCap);

    uint32_t dtSel = static_cast<uint32_t>(spec.dtype);
    uint64_t expectKey = GET_TPL_TILING_KEY(dtSel);
    ExecuteTestCase(para, spec.expect, expectKey, spec.expectRaw, spec.ws);
}

TEST_P(AbsTilingSuite, tiling_math)
{
    DriveOneCase(GetParam());
}

INSTANTIATE_TEST_SUITE_P(WqAbsTiling, AbsTilingSuite, testing::ValuesIn(cases));

}
