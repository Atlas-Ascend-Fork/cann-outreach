/*!
 * \file test_gelu.cpp
 * \brief Gelu 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "gelu_tiling.h"
#include "../../../op_kernel/gelu.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

namespace {
class GmBuffer {
public:
    explicit GmBuffer(size_t bytes) : ptr_(static_cast<uint8_t*>(AscendC::GmAlloc(bytes))) {}
    ~GmBuffer()
    {
        if (ptr_ != nullptr) {
            AscendC::GmFree(ptr_);
        }
    }
    GmBuffer(const GmBuffer&) = delete;
    GmBuffer& operator=(const GmBuffer&) = delete;
    uint8_t* get() const { return ptr_; }

private:
    uint8_t* ptr_;
};
}  // namespace

class GeluKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "GeluKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "GeluKernelTest TearDown" << endl;
    }
};

TEST_F(GeluKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(GeluTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 4;
    std::vector<uint8_t> xHost(xByteSize);
    std::vector<uint8_t> yHost(yByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    GmBuffer xBuf(xByteSize);
    GmBuffer yBuf(yByteSize);
    GmBuffer workspaceBuf(32);
    GmBuffer tilingBuf(tilingDataSize);
    ASSERT_NE(xBuf.get(), nullptr) << "GmAlloc failed for x";
    ASSERT_NE(yBuf.get(), nullptr) << "GmAlloc failed for y";
    ASSERT_NE(workspaceBuf.get(), nullptr) << "GmAlloc failed for workspace";
    ASSERT_NE(tilingBuf.get(), nullptr) << "GmAlloc failed for tiling";
    uint8_t* x = xBuf.get();
    uint8_t* y = yBuf.get();
    uint8_t* workspace = workspaceBuf.get();
    uint8_t* tiling = tilingBuf.get();

    { std::ifstream f(root + "/input/x.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x), 65536); ASSERT_EQ(f.gcount(), 65536); }

    // TODO: 以下 tilingData 字段基于初始模板的 TilingData 结构。
    //       修改 TilingData 结构后请更新字段名和赋值：
    //         参考 op_kernel/gelu_tiling_data.h 中的字段定义
    //         参考 op_host/gelu_tiling.cpp 中的 tiling 计算逻辑
    memset(tiling, 0, tilingDataSize);
    GeluTilingData* tilingData = reinterpret_cast<GeluTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    // TODO: tilingKey 应与 op_host/gelu_tiling.cpp 中 SetTilingKey 设置的值一致
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((gelu<1>), numBlocks, x, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
}
