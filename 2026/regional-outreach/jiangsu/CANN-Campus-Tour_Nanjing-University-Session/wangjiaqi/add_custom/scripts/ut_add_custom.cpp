/*
 * add_custom —— Host 侧单元测试（单算子 aclnn 两段式接口调用）
 *
 * 功能：
 *   1. 从数据目录读取 float16 的 x.bin / y.bin / z.bin(golden)；
 *   2. 通过 aclnnAddCustom 两段式接口在 NPU 上执行 z = x + y；
 *   3. 将 NPU 输出拷回 Host，与 golden 逐元素比较（float16 容差）；
 *   4. 打印统计信息并给出 PASS / FAIL。
 *
 * 编译：见 scripts/build_ut.sh
 * 运行：./ut_add_custom [数据目录] [--shape N2,N1] [--tol 0.5] [--device 0]
 *
 * 依赖：
 *   - CANN 运行环境（已执行 set_env.sh / setenv.bash）
 *   - 已编译安装本算子，生成 aclnn_add_custom.h 与 libcust_opapi.so
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_add_custom.h"   // 算子工程自动生成的单算子 API 头文件

#define CHECK_RET(cond, ret_val)                                       \
    do {                                                               \
        if (!(cond)) {                                                 \
            return ret_val;                                            \
        }                                                              \
    } while (0)

#define CHECK_ACL(expr)                                                \
    do {                                                               \
        auto _r = (expr);                                              \
        if (_r != ACL_SUCCESS) {                                       \
            std::printf("[FAIL] %s -> %d at line %d\n", #expr, (int)_r, \
                        __LINE__);                                     \
            return 1;                                                  \
        }                                                              \
    } while (0)

// IEEE754 float16 -> float（数据为小端，lo 为低字节）
static float halfToFloat(uint8_t lo, uint8_t hi)
{
    uint16_t h = static_cast<uint16_t>(lo | (hi << 8));
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    uint32_t mant = static_cast<uint32_t>(h & 0x3FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;  // ±0
        } else {
            uint32_t e = static_cast<uint32_t>(127 - 15 + 1);
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);  // inf / nan
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

// 读取二进制文件到字节向量
static bool readBin(const std::string& path, std::vector<uint8_t>& out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::printf("[FAIL] cannot open file: %s\n", path.c_str());
        return false;
    }
    f.seekg(0, std::ios::end);
    std::streamsize n = f.tellg();
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(n));
    if (n > 0) {
        f.read(reinterpret_cast<char*>(out.data()), n);
    }
    return static_cast<size_t>(n) == out.size();
}

static bool parseShape(const std::string& s, std::vector<int64_t>& shape)
{
    shape.clear();
    std::string item;
    std::vector<std::string> parts;
    for (char c : s) {
        if (c == ',' || c == ' ') {
            if (!item.empty()) {
                parts.push_back(item);
                item.clear();
            }
        } else {
            item.push_back(c);
        }
    }
    if (!item.empty()) {
        parts.push_back(item);
    }
    for (auto& p : parts) {
        shape.push_back(std::stoll(p));
    }
    return !shape.empty();
}

int main(int argc, char** argv)
{
    // ---- 参数解析 ----
    std::string dataDir = "./data";
    std::string shapeStr = "4,1024";
    float tol = 0.5f;
    int32_t deviceId = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--shape" && i + 1 < argc) {
            shapeStr = argv[++i];
        } else if (a == "--tol" && i + 1 < argc) {
            tol = std::atof(argv[++i]);
        } else if (a == "--device" && i + 1 < argc) {
            deviceId = static_cast<int32_t>(std::atoi(argv[++i]));
        } else if (a.rfind("--", 0) != 0) {
            dataDir = a;  // 位置参数：数据目录
        }
    }
    std::vector<int64_t> shape;
    if (!parseShape(shapeStr, shape)) {
        std::printf("[FAIL] bad --shape: %s\n", shapeStr.c_str());
        return 1;
    }
    if (shape.size() != 2) {
        std::printf("[FAIL] add_custom 规格为 2 维形状 [N2, N1]，收到 %zu 维\n", shape.size());
        return 1;
    }

    const int64_t total = shape[0] * shape[1];
    const size_t bytes = static_cast<size_t>(total) * sizeof(uint16_t);

    // ---- 读取数据 ----
    std::vector<uint8_t> xHost, yHost, zGolden;
    if (!readBin(dataDir + "/x.bin", xHost) ||
        !readBin(dataDir + "/y.bin", yHost) ||
        !readBin(dataDir + "/z.bin", zGolden)) {
        return 1;
    }
    if (xHost.size() != bytes || yHost.size() != bytes || zGolden.size() != bytes) {
        std::printf("[FAIL] data size mismatch: expect %zu bytes (shape [%ld,%ld]), got x=%zu y=%zu z=%zu\n",
                    bytes, shape[0], shape[1], xHost.size(), yHost.size(), zGolden.size());
        return 1;
    }
    std::printf("[INFO] shape=[%ld,%ld] total=%ld elems, tol=%.3f\n",
                shape[0], shape[1], total, tol);

    // ---- 1. 初始化 ----
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // ---- 2. 申请 device 内存并拷贝输入 ----
    void* xDev = nullptr;
    void* yDev = nullptr;
    void* zDev = nullptr;
    CHECK_ACL(aclrtMalloc(&xDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&yDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&zDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(xDev, bytes, xHost.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(yDev, bytes, yHost.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- 3. 创建 aclTensor（float16, ND）----
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    aclTensor* xT = aclCreateTensor(shape.data(), static_cast<uint32_t>(shape.size()), ACL_FLOAT16,
                                    strides.data(), 0, ACL_FORMAT_ND,
                                    shape.data(), static_cast<uint32_t>(shape.size()), xDev);
    aclTensor* yT = aclCreateTensor(shape.data(), static_cast<uint32_t>(shape.size()), ACL_FLOAT16,
                                    strides.data(), 0, ACL_FORMAT_ND,
                                    shape.data(), static_cast<uint32_t>(shape.size()), yDev);
    aclTensor* zT = aclCreateTensor(shape.data(), static_cast<uint32_t>(shape.size()), ACL_FLOAT16,
                                    strides.data(), 0, ACL_FORMAT_ND,
                                    shape.data(), static_cast<uint32_t>(shape.size()), zDev);
    CHECK_RET(xT != nullptr && yT != nullptr && zT != nullptr, 1);

    // ---- 4. 两段式接口：计算 workspace 并执行 ----
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_ACL(aclnnAddCustomGetWorkspaceSize(xT, yT, zT, &workspaceSize, &executor));
    std::printf("[INFO] workspace size = %lu\n", static_cast<unsigned long>(workspaceSize));
    void* workspaceDev = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspaceDev, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK_ACL(aclnnAddCustom(workspaceDev, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // ---- 5. 拷回输出 ----
    std::vector<uint8_t> zHost(bytes);
    CHECK_ACL(aclrtMemcpy(zHost.data(), bytes, zDev, bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    // ---- 6. 与 golden 比较 ----
    uint64_t mismatch = 0;
    uint64_t exactMatch = 0;
    float maxErr = 0.0f;
    for (int64_t i = 0; i < total; ++i) {
        size_t o = static_cast<size_t>(i) * 2;
        float got = halfToFloat(zHost[o], zHost[o + 1]);
        float exp = halfToFloat(zGolden[o], zGolden[o + 1]);
        float err = std::fabs(got - exp);
        if (err > maxErr) {
            maxErr = err;
        }
        if (got == exp) {
            ++exactMatch;
        }
        if (err > tol) {
            ++mismatch;
        }
    }

    std::printf("[INFO] total=%ld exact_match=%llu (%.4f%%) max_abs_err=%.6f tol=%.3f\n",
                total, static_cast<unsigned long long>(exactMatch),
                100.0 * static_cast<double>(exactMatch) / static_cast<double>(total),
                maxErr, tol);

    // ---- 7. 释放资源 ----
    aclDestroyTensor(xT);
    aclDestroyTensor(yT);
    aclDestroyTensor(zT);
    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(zDev);
    if (workspaceDev != nullptr) {
        aclrtFree(workspaceDev);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    // ---- 8. 结论 ----
    if (mismatch == 0) {
        std::printf("[PASS] add_custom 测试通过\n");
        return 0;
    } else {
        std::printf("[FAIL] add_custom 测试失败：mismatch=%llu (err > tol)\n",
                    static_cast<unsigned long long>(mismatch));
        return 2;
    }
}
