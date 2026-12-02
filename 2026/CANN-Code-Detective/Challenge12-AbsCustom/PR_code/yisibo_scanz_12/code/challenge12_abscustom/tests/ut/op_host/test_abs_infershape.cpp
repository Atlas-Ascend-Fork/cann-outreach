#include <gtest/gtest.h>
#include "infershape_case_executor.h"

namespace AbsUT {

class AbsInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "AbsInfershapeTest SetUp." << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "AbsInfershapeTest TearDown." << std::endl;
    }
};

static void RunInfershapeCase(std::initializer_list<int64_t> shape, ge::DataType dtype)
{
    gert::StorageShape xShape = {shape, shape};
    std::vector<gert::InfershapeContextPara::TensorDescription> inputDesc = {{xShape, dtype, ge::FORMAT_ND}};
    std::vector<gert::InfershapeContextPara::TensorDescription> outputDesc = {{xShape, dtype, ge::FORMAT_ND}};
    std::vector<gert::InfershapeContextPara::OpAttr> attrs;
    gert::InfershapeContextPara para("Abs", inputDesc, outputDesc, attrs);

    // Abs 形状推导：输出 shape 与输入一致
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {std::vector<int64_t>(shape)});
}

TEST_F(AbsInfershapeTest, infershape_fp32_static_shape)
{
    RunInfershapeCase({8, 2048}, ge::DT_FLOAT);
}

TEST_F(AbsInfershapeTest, infershape_fp16_static_shape)
{
    RunInfershapeCase({3, 5, 7}, ge::DT_FLOAT16);
}

TEST_F(AbsInfershapeTest, infershape_scalar_shape)
{
    RunInfershapeCase({1}, ge::DT_FLOAT);
}

} // namespace AbsUT
