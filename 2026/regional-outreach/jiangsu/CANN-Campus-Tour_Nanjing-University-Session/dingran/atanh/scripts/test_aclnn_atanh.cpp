/*!
 * \file test_aclnn_atanh.cpp
 * \brief atanh 算子 Host 侧验证程序（aclnn 单算子两段式调用，NPU 真机）
 *
 * 用法：
 *   ./test_aclnn_atanh <input.bin> <output.bin> [N4] [N3] [N2] [N1]
 *     - input.bin  : float16 输入数据（由 gen_data.py 生成）
 *     - output.bin : 本程序写出的 float16 算子输出
 *     - shape      : 4 维 [N4, N3, N2, N1]，缺省 2 3 4 5
 *
 * 流程：加载输入 -> H2D -> aclnnAtanhGetWorkspaceSize -> aclnnAtanh
 *       -> 同步 -> D2H -> 写出 output.bin
 * 前置：算子包已安装（bash build.sh -i），生成 aclnn_atanh.h
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_atanh.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int main(int argc, char** argv)
{
    if (argc < 3) {
        LOG_PRINT("Usage: %s <input.bin> <output.bin> [N4] [N3] [N2] [N1]\n", argv[0]);
        return 2;
    }
    const std::string inPath = argv[1];
    const std::string outPath = argv[2];

    // 解析 shape（4 维，缺省 2,3,4,5）
    std::vector<int64_t> shape = {2, 3, 4, 5};
    if (argc >= 7) {
        shape[0] = atoll(argv[3]);
        shape[1] = atoll(argv[4]);
        shape[2] = atoll(argv[5]);
        shape[3] = atoll(argv[6]);
    }
    for (auto d : shape) {
        if (d <= 0) {
            LOG_PRINT("[ERROR] shape 维度必须为正整数\n");
            return 2;
        }
    }
    int64_t n = 1;
    for (auto d : shape) {
        n *= d;
    }
    const uint64_t byteSize = static_cast<uint64_t>(n) * sizeof(uint16_t);
    LOG_PRINT("[test] shape=[%lld,%lld,%lld,%lld] n=%lld\n", (long long)shape[0], (long long)shape[1],
              (long long)shape[2], (long long)shape[3], (long long)n);

    // 读取输入 input.bin（float16 原始字节）
    std::ifstream in(inPath, std::ios::binary);
    if (!in) {
        LOG_PRINT("[ERROR] 无法打开输入文件: %s\n", inPath.c_str());
        return 1;
    }
    std::vector<uint16_t> xHost(static_cast<size_t>(n));
    in.read(reinterpret_cast<char*>(xHost.data()), static_cast<std::streamsize>(byteSize));
    if (in.gcount() != static_cast<std::streamsize>(byteSize)) {
        LOG_PRINT("[ERROR] 输入文件长度不符: 期望 %llu 字节\n", (unsigned long long)byteSize);
        return 1;
    }
    in.close();

    // ---- ACL 初始化 ----
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return 1);
    int32_t deviceId = 0;
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return 1);
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return 1);

    // ---- 申请 device 内存 + H2D ----
    void* xDev = nullptr;
    void* yDev = nullptr;
    ret = aclrtMalloc(&xDev, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc(x) failed. ERROR: %d\n", ret); return 1);
    ret = aclrtMalloc(&yDev, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc(y) failed. ERROR: %d\n", ret); return 1);
    ret = aclrtMemcpy(xDev, byteSize, xHost.data(), byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("H2D failed. ERROR: %d\n", ret); return 1);

    // ---- 构造 aclTensor（float16 / ND）----
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    aclTensor* xTensor = aclCreateTensor(
        shape.data(), shape.size(), aclDataType::ACL_FLOAT16, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
        shape.data(), shape.size(), xDev);
    aclTensor* yTensor = aclCreateTensor(
        shape.data(), shape.size(), aclDataType::ACL_FLOAT16, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
        shape.data(), shape.size(), yDev);
    if (xTensor == nullptr || yTensor == nullptr) {
        LOG_PRINT("[ERROR] aclCreateTensor failed\n");
        return 1;
    }

    // ---- 第一段接口：workspace 大小 + executor ----
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnAtanhGetWorkspaceSize(xTensor, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAtanhGetWorkspaceSize failed. ERROR: %d\n", ret); return 1);
    LOG_PRINT("[test] workspaceSize=%llu bytes\n", (unsigned long long)workspaceSize);

    // 申请 workspace（本算子 tiling 声明 workspace = 0，此处仍做通用处理）
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("workspace malloc failed. ERROR: %d\n", ret); return 1);
    }

    // ---- 第二段接口：执行 ----
    ret = aclnnAtanh(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAtanh failed. ERROR: %d\n", ret); return 1);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return 1);

    // ---- D2H + 写出 output.bin ----
    std::vector<uint16_t> yHost(static_cast<size_t>(n), 0);
    ret = aclrtMemcpy(yHost.data(), byteSize, yDev, byteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("D2H failed. ERROR: %d\n", ret); return 1);

    std::ofstream out(outPath, std::ios::binary);
    if (!out) {
        LOG_PRINT("[ERROR] 无法打开输出文件: %s\n", outPath.c_str());
        return 1;
    }
    out.write(reinterpret_cast<const char*>(yHost.data()), static_cast<std::streamsize>(byteSize));
    out.close();
    LOG_PRINT("[test] 算子执行成功，输出已写入 %s\n", outPath.c_str());

    // ---- 释放资源 ----
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclrtFree(xDev);
    aclrtFree(yDev);
    if (workspaceSize > 0) {
        aclrtFree(workspace);
    }
    // 注：与集训营模板一致，不显式销毁 executor（进程退出时自动回收）
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
