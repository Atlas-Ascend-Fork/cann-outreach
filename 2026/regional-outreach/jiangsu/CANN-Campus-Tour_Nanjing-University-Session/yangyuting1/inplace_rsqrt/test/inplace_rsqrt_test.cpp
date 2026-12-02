/*
 * InplaceRsqrt ACL 调用示例
 *
 * 流程: aclInit -> 创建输入张量(4D half, ND) -> 申请 device 内存 ->
 *       拷入 -> 加载 kernel -> 设置 tiling -> launch -> 拷回校验
 *
 * 说明: kernel 加载方式取决于打包形态。
 *   - 若已注册为算子库，通过 aclnnInplaceRsqrt 三段式接口调用；
 *   - 若使用离线 kernel(.o)，通过 aclrtBinary + aclrtLaunchKernel 直接拉起。
 * 本示例演示离线 kernel 直接拉起方式，便于单算子调试。
 */
#include "acl/acl.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <cstring>

// 与 op_host/inplace_rsqrt_tiling.h 中的字段保持二进制一致
struct InplaceRsqrtTilingData {
    uint32_t totalNum;
    uint32_t coreNum;
    uint32_t perCoreNum;
    uint32_t perCoreRemain;
    uint32_t tileNum;
    uint32_t alignCount;
};

#define CHECK_ACL(ret)                                                     \
    do {                                                                   \
        if ((ret) != ACL_SUCCESS) {                                        \
            fprintf(stderr, "ACL error %d at %s:%d\n", ret, __FILE__, __LINE__); \
            return 1;                                                      \
        }                                                                  \
    } while (0)

// IEEE 754 half <-> float 转换（host 侧校验用）
static inline void float2half(float f, uint16_t &h)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t frac = x & 0x7FFFFF;
    if (exp <= 0) {
        h = static_cast<uint16_t>(sign); // 欠正规/0，本测试用例不涉及
    } else if (exp >= 31) {
        h = static_cast<uint16_t>(sign | 0x7C00);
    } else {
        h = static_cast<uint16_t>(sign | (exp << 10) | (frac >> 13));
    }
}

static inline void half2float(uint16_t h, float &f)
{
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t frac = h & 0x3FF;
    uint32_t x;
    if (exp == 0) {
        if (frac == 0) {
            x = sign; // ±0
        } else {      // 欠正规半精度转正规 float
            exp = 127 - 15 + 1;
            while ((frac & 0x400) == 0) {
                frac <<= 1;
                --exp;
            }
            frac &= 0x3FF;
            x = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 0x1F) {
        x = sign | 0x7F800000 | (frac << 13); // inf/nan
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (frac << 13);
    }
    memcpy(&f, &x, 4);
}

// 读取 kernel 二进制文件
static int ReadFile(const char *path, void *&buf, size_t &size)
{
    FILE *fp = fopen(path, "rb");
    if (fp == nullptr) {
        fprintf(stderr, "cannot open %s\n", path);
        return ACL_ERROR_FAILURE;
    }
    fseek(fp, 0, SEEK_END);
    size = static_cast<size_t>(ftell(fp));
    fseek(fp, 0, SEEK_SET);
    buf = malloc(size);
    if (buf == nullptr || fread(buf, 1, size, fp) != size) {
        fprintf(stderr, "cannot read %s\n", path);
        fclose(fp);
        return ACL_ERROR_FAILURE;
    }
    fclose(fp);
    return ACL_SUCCESS;
}

int main()
{
    // 4D shape [N4, N3, N2, N1]
    const std::vector<int64_t> shape = {4, 8, 128, 256};
    uint32_t totalNum = 1;
    for (auto d : shape) {
        totalNum *= static_cast<uint32_t>(d);
    }
    size_t byteLen = totalNum * sizeof(uint16_t);

    // 1) 初始化 ACL
    CHECK_ACL(aclInit(nullptr));
    int32_t devId = 0;
    CHECK_ACL(aclrtSetDevice(devId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 2) 构造输入数据并拷入 device（原位算子：输入同时是输出）
    std::vector<uint16_t> h_in(totalNum);
    for (uint32_t i = 0; i < totalNum; ++i) {
        float f = 1.0f + static_cast<float>(i % 1000) / 1000.0f; // (1, 2) 区间，1/sqrt 结果稳定
        uint16_t h;
        float2half(f, h);
        h_in[i] = h;
    }
    void *d_self = nullptr;
    CHECK_ACL(aclrtMalloc(&d_self, byteLen, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMemcpy(d_self, byteLen, h_in.data(), byteLen, ACL_MEMCPY_HOST_TO_DEVICE));

    // 3) 构造 tiling（与 host TilingFunc 的策略一致）
    uint32_t coreNum = 8; // 按实际 SoC 调整
    InplaceRsqrtTilingData tiling{};
    tiling.totalNum = totalNum;
    tiling.coreNum = coreNum;
    tiling.perCoreNum = totalNum / coreNum;
    tiling.perCoreRemain = totalNum % coreNum;
    tiling.tileNum = 16384;
    tiling.alignCount = 16;

    void *d_tiling = nullptr;
    CHECK_ACL(aclrtMalloc(&d_tiling, sizeof(tiling), ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMemcpy(d_tiling, sizeof(tiling), &tiling, sizeof(tiling), ACL_MEMCPY_HOST_TO_DEVICE));

    // 4) 加载 kernel 并 launch（inplace_rsqrt.o 由 build.sh 编译产出）
    void *bin = nullptr;
    size_t binSize = 0;
    CHECK_ACL(ReadFile("build/inplace_rsqrt.o", bin, binSize));
    aclrtBin binary = nullptr;
    CHECK_ACL(aclrtBinaryLoadFromBin(bin, binSize, &binary));

    aclrtArgsDesc *args = nullptr; // 无参描述符：直接按指针数组传入
    void *kernelArgs[2] = {&d_self, &d_tiling};
    CHECK_ACL(aclrtLaunchKernel(binary, "inplace_rsqrt", coreNum, 1, 1, args, kernelArgs, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 5) 拷回并校验
    std::vector<uint16_t> h_out(totalNum);
    CHECK_ACL(aclrtMemcpy(h_out.data(), byteLen, d_self, byteLen, ACL_MEMCPY_DEVICE_TO_HOST));

    int err = 0;
    for (uint32_t i = 0; i < totalNum; ++i) {
        float x, y;
        half2float(h_in[i], x);
        half2float(h_out[i], y);
        float expect = 1.0f / std::sqrt(x);
        if (std::fabs(y - expect) > 1e-2f) {
            if (err < 5) {
                printf("mismatch idx=%u in=%f out=%f expect=%f\n", i, x, y, expect);
            }
            ++err;
        }
    }
    printf(err == 0 ? "RESULT: PASS (%u elements)\n" : "RESULT: FAIL (%d mismatches)\n",
           err == 0 ? totalNum : err);

    // 6) 清理
    aclrtFree(d_self);
    aclrtFree(d_tiling);
    aclrtDestroyStream(stream);
    aclrtResetDevice(devId);
    aclFinalize();
    return err == 0 ? 0 : 1;
}
