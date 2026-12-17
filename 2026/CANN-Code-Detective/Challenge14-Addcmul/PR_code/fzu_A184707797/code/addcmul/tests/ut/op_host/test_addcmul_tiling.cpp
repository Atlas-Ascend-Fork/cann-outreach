#include <cstring>
#include <initializer_list>

#include <gtest/gtest.h>
#include "addcmul_tiling_data.h"
#include "tiling_case_executor.h"

namespace {
struct TilingCase {
    const char* name;
    std::initializer_list<int64_t> shape;
    ge::DataType dtype;
    uint64_t availableAiv;
    size_t blockDim;
    int64_t tilingKey;
    AddcmulTilingData expected;
};

const TilingCase cases[] = {
    {"Float32Aligned", {8, 2048}, ge::DT_FLOAT, 10, 6, 1, {42, 4, 64, 2752, 0.5f, 0}},
    {"Float16CoreLimit", {8, 2048}, ge::DT_FLOAT16, 2, 2, 0, {64, 0, 128, 8192, 0.5f, 0}},
    {"Float16Tail", {3, 43}, ge::DT_FLOAT16, 10, 1, 0, {1, 0, 128, 256, 0.5f, 1}},
};

class AddcmulTilingTest : public testing::TestWithParam<TilingCase> {};

TEST_P(AddcmulTilingTest, DispatchAndSplit)
{
    const auto& test = GetParam();
    const gert::StorageShape shape{test.shape, test.shape};
    const gert::TilingContextPara::TensorDescription tensor{shape, test.dtype, ge::FORMAT_ND};
    const std::vector<gert::TilingContextPara::TensorDescription> inputs{tensor, tensor, tensor};
    const std::vector<gert::TilingContextPara::TensorDescription> outputs{tensor};
    const std::vector<gert::TilingContextPara::OpAttr> attrs{
        {"value", Ops::Math::AnyValue::CreateFrom<float>(0.5f)}};
    struct AddcmulCompileInfo {} compileInfo;
    constexpr uint64_t kUbSize = 192 * 1024;
    constexpr uint64_t kMaxTilingSize = 4096;
    const gert::TilingContextPara context(
        "Addcmul", inputs, outputs, attrs, &compileInfo, test.availableAiv, kUbSize, kMaxTilingSize);

    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(context, result));
    EXPECT_EQ(result.tilingKey, test.tilingKey);
    EXPECT_EQ(result.blockNum, test.blockDim);
    EXPECT_EQ(result.workspaceSizes, (std::vector<int64_t>{0}));
    ASSERT_EQ(result.tilingDataSize, sizeof(AddcmulTilingData));

    AddcmulTilingData actual;
    std::memcpy(&actual, result.tilingData.get(), sizeof(actual));
    EXPECT_EQ(actual.groupsPerCore, test.expected.groupsPerCore);
    EXPECT_EQ(actual.extraCores, test.expected.extraCores);
    EXPECT_EQ(actual.granuleElems, test.expected.granuleElems);
    EXPECT_EQ(actual.tileElems, test.expected.tileElems);
    EXPECT_FLOAT_EQ(actual.value, test.expected.value);
    EXPECT_EQ(actual.tailElems, test.expected.tailElems);
}

INSTANTIATE_TEST_SUITE_P(
    Addcmul, AddcmulTilingTest, testing::ValuesIn(cases),
    [](const testing::TestParamInfo<TilingCase>& info) { return info.param.name; });
}  // namespace
