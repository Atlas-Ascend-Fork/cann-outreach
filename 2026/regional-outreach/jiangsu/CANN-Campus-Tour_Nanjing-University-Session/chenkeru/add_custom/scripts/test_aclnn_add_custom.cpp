/*!
 * \file test_aclnn_add_custom.cpp
 * \brief add_custom NPU 端到端验证（aclnn 两段式调用）
 *
 * 流程：
 *   1. 初始化 ACL 环境（device / context / stream）
 *   2. 准备输入 x/y：优先读取 data_dir/x.bin、y.bin（小端 float16 裸数据，
 *      可由 gen_data.py 生成）；不存在则确定性自生成并落盘
 *   3. host 侧计算 golden：z = x + y（float 求和后舍入到 float16）
 *   4. 上传 x/y -> aclnnAddCustomGetWorkspaceSize -> aclnnAddCustom
 *   5. 回读 z，与 golden 做 MERE/MARE 比对，并将 NPU 输出写入 data_dir/z.bin
 *      （供 verify_result.py 独立复核）
 *
 * 用法：
 *   ./test_aclnn_add_custom [data_dir]     # data_dir 缺省 ./data
 * 退出码：0 = PASS，非 0 = FAIL
 */

#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include <aclnn_add_custom.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#define CHECK_ACL(expr)                                                          \
    do {                                                                         \
        aclRet _ret = (expr);                                                    \
        if (_ret != ACL_SUCCESS) {                                               \
            std::fprintf(stderr, "[ACL ERROR] %s failed: ret=%d (line %d)\n",    \
                         #expr, static_cast<int>(_ret), __LINE__);               \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

#define CHECK_TPIPE(expr)                                                        \
    do {                                                                         \
        TPipeRet _tpret = (expr);                                                \
        if (_tpret != TPipeRet::SUCCESS) {                                       \
            std::fprintf(stderr, "[ACLNN ERROR] %s failed: ret=%d (line %d)\n",  \
                         #expr, static_cast<int>(_tpret), __LINE__);             \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

#define SIZE_N2 8
#define SIZE_N1 2048
#define SIZE_TOTAL (SIZE_N2 * SIZE_N1)

// ---------------- float <-> float16（IEEE 754，round-to-nearest-even） ----------------
static uint16_t FloatToHalf(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = x & 0x7FFFFFu;

    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // 溢出 -> inf
    }
    if (exp > 0) {
        // 规格数：保留高 10 位尾数，对低 13 位做就近舍入（half-to-even）
        uint32_t outMant = mant >> 13;
        uint32_t rem = mant & 0x1FFFu;
        const uint32_t halfway = 0x1000u;
        if (rem > halfway || (rem == halfway && (outMant & 1u))) {
            ++outMant;
        }
        uint32_t outExp = static_cast<uint32_t>(exp);
        if (outMant >= 0x400u) { // 舍入进位到指数
            outMant -= 0x400u;
            ++outExp;
            if (outExp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
        return static_cast<uint16_t>(sign | (outExp << 10) | outMant);
    }
    // 非规格数 / 零
    uint32_t m24 = mant | 0x800000u; // 补隐含 1
    const int shift = 14 - exp; // 右移 (14 - exp) 位
    if (shift >= 32) {
        return static_cast<uint16_t>(sign);
    }
    uint32_t m = m24 >> shift;
    const uint32_t rem = m24 & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (m & 1u))) {
        ++m;
    }
    if (m >= 0x400u) { // 舍入进位到规格数边界
        return static_cast<uint16_t>(sign | 0x400u);
    }
    return static_cast<uint16_t>(sign | (m & 0x3FFu));
}

static float HalfToFloat(uint16_t h)
{
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            int e = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            x = sign | (static_cast<uint32_t>(e) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

// ---------------- 确定性伪随机（LCG，[0.01, 1.0)），与 gen_data.py 参数一致 ----------------
static std::vector<uint16_t> MakeRandomHalfs(uint32_t count, uint32_t seed)
{
    std::vector<uint16_t> v(count);
    uint32_t state = seed;
    for (uint32_t i = 0; i < count; ++i) {
        state = state * 1664525u + 1013904223u;
        double r = static_cast<double>((state >> 8) & 0xFFFFFFu) / static_cast<double>(0xFFFFFFu);
        float f = 0.01f + static_cast<float>(r) * 0.99f;
        v[i] = FloatToHalf(f);
    }
    return v;
}

// ---------------- bin 文件 IO（小端 float16 裸数据） ----------------
static bool ReadHalfBin(const std::string& path, std::vector<uint16_t>& out, size_t expect)
{
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        return false;
    }
    out.resize(expect);
    size_t n = std::fread(out.data(), 2, expect, fp);
    std::fclose(fp);
    return n == expect;
}

static bool WriteHalfBin(const std::string& path, const std::vector<uint16_t>& v)
{
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (fp == nullptr) {
        return false;
    }
    size_t n = std::fwrite(v.data(), 2, v.size(), fp);
    std::fclose(fp);
    return n == v.size();
}

int main(int argc, char** argv)
{
    const std::string dataDir = (argc > 1) ? argv[1] : "./data";
    std::filesystem::create_directories(dataDir);

    // 1. 准备输入
    std::vector<uint16_t> xH(SIZE_TOTAL), yH(SIZE_TOTAL);
    const std::string xPath = dataDir + "/x.bin";
    const std::string yPath = dataDir + "/y.bin";
    if (ReadHalfBin(xPath, xH, SIZE_TOTAL) && ReadHalfBin(yPath, yH, SIZE_TOTAL)) {
        std::printf("[INFO] Loaded inputs from %s\n", dataDir.c_str());
    } else {
        xH = MakeRandomHalfs(SIZE_TOTAL, 0xA11CEu);
        yH = MakeRandomHalfs(SIZE_TOTAL, 0xB22CEu);
        WriteHalfBin(xPath, xH);
        WriteHalfBin(yPath, yH);
        std::printf("[INFO] Self-generated inputs, wrote %s\n", dataDir.c_str());
    }

    // 2. golden：float 求和后舍入到 float16
    std::vector<uint16_t> golden(SIZE_TOTAL);
    for (int i = 0; i < SIZE_TOTAL; ++i) {
        golden[i] = FloatToHalf(HalfToFloat(xH[i]) + HalfToFloat(yH[i]));
    }

    // 3. ACL 初始化
    CHECK_ACL(aclInit(nullptr));
    aclrtContext* context = nullptr;
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtSetDevice(0));
    CHECK_ACL(aclrtCreateContext(&context, 0));
    CHECK_ACL(aclrtCreateStream(&stream));

    const size_t bytes = static_cast<size_t>(SIZE_TOTAL) * 2;
    void* xD = nullptr;
    void* yD = nullptr;
    void* zD = nullptr;
    CHECK_ACL(aclrtMalloc(&xD, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&yD, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&zD, bytes, ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(xD, bytes, xH.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(yD, bytes, yH.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // 4. aclnn 两段式调用（shape [N2, N1] / float16 / ND）
    const std::vector<int64_t> shape{static_cast<int64_t>(SIZE_N2), static_cast<int64_t>(SIZE_N1)};
    auto* xDesc = new aclTensor();
    auto* yDesc = new aclTensor();
    auto* zDesc = new aclTensor();
    for (aclTensor* d : {xDesc, yDesc, zDesc}) {
        d->SetDataFormat(ACL_FORMAT_ND);
        d->SetShape(shape);
        d->SetDataType(ACL_FLOAT16);
    }
    xDesc->SetStorage(xD);
    yDesc->SetStorage(yD);
    zDesc->SetStorage(zD);

    void* workspace = nullptr;
    uint64_t workspaceSize = 0;
    CHECK_TPIPE(aclnnAddCustomGetWorkspaceSize(xDesc, yDesc, zDesc, &workspaceSize, &workspace));
    std::printf("[INFO] workspaceSize = %llu\n", static_cast<unsigned long long>(workspaceSize));

    aclOpExecutor* executor = aclnnCreateExecutor();
    CHECK_TPIPE(aclnnAddCustom(workspace, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 5. 回读 + MERE/MARE 比对
    std::vector<uint16_t> zH(SIZE_TOTAL);
    CHECK_ACL(aclrtMemcpy(zH.data(), bytes, zD, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteHalfBin(dataDir + "/z.bin", zH);

    float mere = 0.0f;
    float mare = 0.0f;
    int32_t mismatch = 0;
    for (int i = 0; i < SIZE_TOTAL; ++i) {
        const float a = HalfToFloat(zH[i]);
        const float b = HalfToFloat(golden[i]);
        const float diff = std::fabs(a - b);
        const float rel = diff / std::fmax(std::fabs(b), 1e-12f);
        if (diff > mere) {
            mere = diff;
        }
        if (rel > mare) {
            mare = rel;
        }
        if (zH[i] != golden[i]) {
            ++mismatch;
        }
    }
    // float16 逐元素加法为精确运算，理论上 MERE/MARE 应为 0；
    // 阈值用于容忍不同实现路径的舍入差异
    const float MERE_TH = 1e-3f; // ~2^-10
    const float MARE_TH = 1e-2f; // ~10*2^-10
    const bool pass = (mere < MERE_TH) && (mare < MARE_TH);

    std::printf("[RESULT] shape=[%d,%d] dtype=float16 total=%d\n", SIZE_N2, SIZE_N1, SIZE_TOTAL);
    std::printf("[RESULT] MERE=%.8f (threshold %.8f), MARE=%.8f (threshold %.8f), mismatch=%d/%d\n",
                mere, MERE_TH, mare, MARE_TH, mismatch, SIZE_TOTAL);
    std::printf(pass ? "[RESULT] PASS\n" : "[RESULT] FAIL\n");

    // 6. 清理
    delete xDesc;
    delete yDesc;
    delete zDesc;
    (void)aclrtFree(xD);
    (void)aclrtFree(yD);
    (void)aclrtFree(zD);
    (void)aclrtDestroyStream(stream);
    (void)aclrtDestroyContext(context);
    (void)aclFinalize();
    return pass ? 0 : 1;
}
