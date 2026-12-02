#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "addcmul_tiling_data.h"
#include "../../../op_kernel/addcmul_tiling_key.h"

namespace AddcmulUT {
using namespace std;
using namespace ge;
using namespace gert;
static const string OP_NAME = "Addcmul";

struct AddcmulCaseSpec {
    string tag;
    initializer_list<int64_t> dims;
    DataType dtype;
    Format fmt;
    float value;             /* 属性 value */
    string soc;
    graphStatus expect;
    string expectRaw;        /* tilingData 按 int64 逐字期望（3 词） */
    vector<size_t> ws;
    uint64_t aivTotal;
    uint64_t ubBytes;
    uint64_t rawCap;
};

/*
 * 期望值推演（aivTotal=64、ubBytes=256KB、粒度=64B）：
 *   fp32 {2048,12}=24576, value=0.25：cores=1，span=24576，cap=4096 → tile=4096
 *         word1 = 24576|(4096<<32)=17592186068992，word2 = 0.25f 位型 = 1048576000
 *   fp16 {1024,20}=20480, value=-0.5：span=20480，cap=8192 → tile=8192
 *         word1 = 20480|(8192<<32)=35184372109312，word2 = -0.5f 位型 = 3204448256
 * 期望 tilingKey 由 GET_TPL_TILING_KEY(dtype) 同源计算，dtype 分支显式覆盖。
 */
static AddcmulCaseSpec cases[] = {
    {"wq_addcmul_f32", {2048, 12}, DT_FLOAT, FORMAT_ND, 0.25f, "Ascend910B", GRAPH_SUCCESS,
     "24576 17592186068992 1048576000 ", {0}, 64, 262144, 4096},
    {"wq_addcmul_f16", {1024, 20}, DT_FLOAT16, FORMAT_ND, -0.5f, "Ascend910B", GRAPH_SUCCESS,
     "20480 35184372109312 3204448256 ", {0}, 64, 262144, 4096},
};

class AddcmulTilingSuite : public testing::TestWithParam<AddcmulCaseSpec> {
protected:
    static void SetUpTestCase() { cout << "[AddcmulUT] host tiling suite start" << endl; }
    static void TearDownTestCase() { cout << "[AddcmulUT] host tiling suite done" << endl; }
};

struct AddcmulHostTag {} hostTag;

void DriveOneCase(const AddcmulCaseSpec& spec)
{
    StorageShape aShape = {spec.dims, spec.dims};
    StorageShape bShape = {spec.dims, spec.dims};
    StorageShape cShape = {spec.dims, spec.dims};
    StorageShape yShape = {spec.dims, spec.dims};
    vector<gert::TilingContextPara::TensorDescription> ins(
        {{aShape, spec.dtype, spec.fmt}, {bShape, spec.dtype, spec.fmt}, {cShape, spec.dtype, spec.fmt}});
    vector<gert::TilingContextPara::TensorDescription> outs({{yShape, spec.dtype, spec.fmt}});
    /* 注入属性 value */
    vector<gert::TilingContextPara::OpAttr> attrs_(
        {gert::TilingContextPara::OpAttr("value", Ops::Math::AnyValue::CreateFrom<float>(spec.value))});

    gert::TilingContextPara para(OP_NAME, ins, outs, attrs_, &hostTag,
                                 spec.aivTotal, spec.ubBytes, spec.rawCap);

    uint32_t dtSel = static_cast<uint32_t>(spec.dtype);
    uint64_t expectKey = GET_TPL_TILING_KEY(dtSel);
    ExecuteTestCase(para, spec.expect, expectKey, spec.expectRaw, spec.ws);
}

TEST_P(AddcmulTilingSuite, tiling_math)
{
    DriveOneCase(GetParam());
}

INSTANTIATE_TEST_SUITE_P(WqAddcmulTiling, AddcmulTilingSuite, testing::ValuesIn(cases));

}
