#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "sqrt_tiling_data.h"
#include "../../../op_kernel/sqrt_tiling_key.h"

namespace SqrtUT {
using namespace std;
using namespace ge;
using namespace gert;
static const string OP_NAME = "Sqrt";

struct SqrtCaseSpec {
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
 * 期望值推演（aivTotal=64、ubBytes=256KB）：
 *   fp32: total=4*4096=16384，gran=16，cap=256K/(16*4)=4096
 *         cores=1，span=16384（已对齐），tile=min(16384,4096)=4096
 *         word1 = 16384 | (4096<<32) = 17592186060800
 *   fp16: total=2*8192=16384，gran=32，cap=256K/(16*2)=8192
 *         cores=1，span=16384，tile=8192
 *         word1 = 16384 | (8192<<32) = 35184372105216
 * 期望 tilingKey 由 GET_TPL_TILING_KEY(dtype) 与实现同源计算，
 * 保证 float / float16 两个模板分支各自被显式覆盖。
 */
static SqrtCaseSpec cases[] = {
    {"wq_sqrt_f32", {4, 4096}, DT_FLOAT, FORMAT_ND, "Ascend910B", GRAPH_SUCCESS, "16384 17592186060800 ", {0}, 64, 262144, 4096},
    {"wq_sqrt_f16", {2, 8192}, DT_FLOAT16, FORMAT_ND, "Ascend910B", GRAPH_SUCCESS, "16384 35184372105216 ", {0}, 64, 262144, 4096},
};

class SqrtTilingSuite : public testing::TestWithParam<SqrtCaseSpec> {
protected:
    static void SetUpTestCase() { cout << "[SqrtUT] host tiling suite start" << endl; }
    static void TearDownTestCase() { cout << "[SqrtUT] host tiling suite done" << endl; }
};

struct SqrtHostTag {} hostTag;

void DriveOneCase(const SqrtCaseSpec& spec)
{
    StorageShape xShape = {spec.dims, spec.dims};
    StorageShape yShape = {spec.dims, spec.dims};
    vector<gert::TilingContextPara::TensorDescription> ins({{xShape, spec.dtype, spec.fmt}});
    vector<gert::TilingContextPara::TensorDescription> outs({{yShape, spec.dtype, spec.fmt}});
    vector<gert::TilingContextPara::OpAttr> noAttrs;

    gert::TilingContextPara para(OP_NAME, ins, outs, noAttrs, &hostTag,
                                 spec.aivTotal, spec.ubBytes, spec.rawCap);

    /* 期望 tilingKey 与 op_host 实现同源：ASCENDC_TPL_SEL_PARAM 内部即本宏 */
    uint32_t dtSel = static_cast<uint32_t>(spec.dtype);
    uint64_t expectKey = GET_TPL_TILING_KEY(dtSel);
    ExecuteTestCase(para, spec.expect, expectKey, spec.expectRaw, spec.ws);
}

TEST_P(SqrtTilingSuite, tiling_math)
{
    DriveOneCase(GetParam());
}

INSTANTIATE_TEST_SUITE_P(WqSqrtTiling, SqrtTilingSuite, testing::ValuesIn(cases));

}
