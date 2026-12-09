#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "leakyrelu_tiling_data.h"
#include "../../../op_kernel/leakyrelu_tiling_key.h"

namespace LeakyreluUT {
using namespace std;
using namespace ge;
using namespace gert;
static const string OP_NAME = "Leakyrelu";

struct LeakyreluCaseSpec {
    string tag;
    initializer_list<int64_t> dims;
    DataType dtype;
    Format fmt;
    float slope;             /* 属性 negative_slope */
    string soc;
    graphStatus expect;
    string expectRaw;        /* tilingData 按 int64 逐字期望（3 词：numElems / span|tile / slope 位型） */
    vector<size_t> ws;
    uint64_t aivTotal;
    uint64_t ubBytes;
    uint64_t rawCap;
};

/*
 * 期望值推演（aivTotal=64、ubBytes=256KB、粒度=64B）：
 *   fp32 {4,4096}=16384, slope=0.2：cores=1，span=16384，cap=4096 → tile=4096
 *         word1 = 16384|(4096<<32)=17592186060800，word2 = 0.2f 位型 = 1045220557
 *   fp16 {2,8192}=16384, slope=0.3：span=16384，cap=8192 → tile=8192
 *         word1 = 16384|(8192<<32)=35184372105216，word2 = 0.3f 位型 = 1050253722
 * 期望 tilingKey 由 GET_TPL_TILING_KEY(dtype) 同源计算，FLOAT/FLOAT16 分支显式覆盖。
 */
static LeakyreluCaseSpec cases[] = {
    {"wq_leakyrelu_f32", {4, 4096}, DT_FLOAT, FORMAT_ND, 0.2f, "Ascend910B", GRAPH_SUCCESS,
     "16384 17592186060800 1045220557 ", {0}, 64, 262144, 4096},
    {"wq_leakyrelu_f16", {2, 8192}, DT_FLOAT16, FORMAT_ND, 0.3f, "Ascend910B", GRAPH_SUCCESS,
     "16384 35184372105216 1050253722 ", {0}, 64, 262144, 4096},
};

class LeakyreluTilingSuite : public testing::TestWithParam<LeakyreluCaseSpec> {
protected:
    static void SetUpTestCase() { cout << "[LeakyreluUT] host tiling suite start" << endl; }
    static void TearDownTestCase() { cout << "[LeakyreluUT] host tiling suite done" << endl; }
};

struct LeakyreluHostTag {} hostTag;

void DriveOneCase(const LeakyreluCaseSpec& spec)
{
    StorageShape xShape = {spec.dims, spec.dims};
    StorageShape yShape = {spec.dims, spec.dims};
    vector<gert::TilingContextPara::TensorDescription> ins({{xShape, spec.dtype, spec.fmt}});
    vector<gert::TilingContextPara::TensorDescription> outs({{yShape, spec.dtype, spec.fmt}});
    /* 注入属性 negative_slope */
    vector<gert::TilingContextPara::OpAttr> attrs_(
        {gert::TilingContextPara::OpAttr("negative_slope", Ops::Math::AnyValue::CreateFrom<float>(spec.slope))});

    gert::TilingContextPara para(OP_NAME, ins, outs, attrs_, &hostTag,
                                 spec.aivTotal, spec.ubBytes, spec.rawCap);

    uint32_t dtSel = static_cast<uint32_t>(spec.dtype);
    uint64_t expectKey = GET_TPL_TILING_KEY(dtSel);
    ExecuteTestCase(para, spec.expect, expectKey, spec.expectRaw, spec.ws);
}

TEST_P(LeakyreluTilingSuite, tiling_math)
{
    DriveOneCase(GetParam());
}

INSTANTIATE_TEST_SUITE_P(WqLeakyreluTiling, LeakyreluTilingSuite, testing::ValuesIn(cases));

}
