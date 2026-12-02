/**
 * @file test_aclnn_relu.cpp
 * @brief Relu 自定义算子 aclnn 单算子调用测试
 *
 * 前置条件：
 *   1) 已执行 bash build.sh package 并安装算子包（./custom_opp_relu.run）
 *   2) 运行环境有 NPU（本程序需要真实 device）
 *
 * 功能：
 *   读取 input_x.bin（float16 / ND / 4 维）-> 调用 aclnnRelu -> 写出 output_y.bin
 *
 * 编译示例：
 *   g++ scripts/test_aclnn_relu.cpp -o build_out/test_aclnn_relu \
 *       -I${ASCEND_HOME_PATH}/include \
 *       -I${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/include \
 *       -L${ASCEND_HOME_PATH}/lib64 \
 *       -L${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib \
 *       -lcust_opapi -lascendcl -lnnopbase -lm
 *
 * 运行示例：
 *   ./build_out/test_aclnn_relu build_out/testdata/input_x.bin \
 *                               build_out/testdata/output_y.bin 2,3,5,7
 */

#include <acl/acl.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "aclnn_relu.h"

namespace {

constexpr int64_t kDims = 4;

std::vector<uint8_t> ReadFile(const std::string& path)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        printf("[ERROR] 打开文件失败：%s\n", path.c_str());
        return {};
    }
    std::streamsize size = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buffer(static_cast<size_t>(size));
    if (size > 0 && !in.read(reinterpret_cast<char*>(buffer.data()), size)) {
        printf("[ERROR] 读取文件失败：%s\n", path.c_str());
        return {};
    }
    return buffer;
}

bool WriteFile(const std::string& path, const void* data, size_t size)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        printf("[ERROR] 创建文件失败：%s\n", path.c_str());
        return false;
    }
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    return out.good();
}

// 解析 "2,3,5,7" 形式的 4 维 shape
bool ParseShape(const char* text, int64_t* dims)
{
    int count = 0;
    const char* p = text;
    while (*p != '\0' && count < static_cast<int>(kDims)) {
        char* end = nullptr;
        long long value = std::strtoll(p, &end, 10);
        if (end == p) {
            return false;
        }
        dims[count++] = static_cast<int64_t>(value);
        p = (*end == ',') ? end + 1 : end;
    }
    return count == static_cast<int>(kDims);
}

}  // namespace

int main(int argc, char** argv)
{
    const std::string xPath = (argc > 1) ? argv[1] : "build_out/testdata/input_x.bin";
    const std::string yPath = (argc > 2) ? argv[2] : "build_out/testdata/output_y.bin";
    const char* shapeText = (argc > 3) ? argv[3] : "2,3,5,7";

    int64_t shape[kDims] = {2, 3, 5, 7};
    if (!ParseShape(shapeText, shape)) {
        printf("[ERROR] shape 解析失败：%s（示例：2,3,5,7）\n", shapeText);
        return -1;
    }
    int64_t elementCount = 1;
    for (int64_t i = 0; i < kDims; ++i) {
        elementCount *= shape[i];
    }

    // ---- 读取输入 ----
    std::vector<uint8_t> hostIn = ReadFile(xPath);
    if (hostIn.size() != static_cast<size_t>(elementCount) * sizeof(uint16_t)) {
        printf("[ERROR] 输入文件大小不匹配：期望 %lld B，实际 %zu B\n",
               static_cast<long long>(elementCount * 2), hostIn.size());
        return -1;
    }

    // ---- ACL 初始化 ----
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        printf("[ERROR] aclInit 失败：%d\n", ret);
        return -1;
    }
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        printf("[ERROR] aclrtSetDevice 失败：%d\n", ret);
        aclFinalize();
        return -1;
    }
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        printf("[ERROR] aclrtCreateStream 失败：%d\n", ret);
        aclrtResetDevice(0);
        aclFinalize();
        return -1;
    }

    // ---- device 内存 ----
    void* devIn = nullptr;
    void* devOut = nullptr;
    const size_t bytes = static_cast<size_t>(elementCount) * sizeof(uint16_t);
    aclrtMalloc(&devIn, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devOut, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(devIn, bytes, hostIn.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemset(devOut, bytes, 0, bytes);

    // ---- aclTensor ----
    int64_t strides[kDims] = {shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1};
    aclTensor* xTensor = aclCreateTensor(shape, kDims, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND,
                                         shape, kDims, devIn);
    aclTensor* yTensor = aclCreateTensor(shape, kDims, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND,
                                         shape, kDims, devOut);
    if (xTensor == nullptr || yTensor == nullptr) {
        printf("[ERROR] aclCreateTensor 失败\n");
        return -1;
    }

    // ---- 调用 aclnnRelu ----
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnReluGetWorkspaceSize(xTensor, yTensor, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        printf("[ERROR] aclnnReluGetWorkspaceSize 失败：%d\n", ret);
        return -1;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnRelu(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        printf("[ERROR] aclnnRelu 失败：%d\n", ret);
        return -1;
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        printf("[ERROR] aclrtSynchronizeStream 失败：%d\n", ret);
        return -1;
    }

    // ---- 回写结果 ----
    std::vector<uint8_t> hostOut(bytes);
    aclrtMemcpy(hostOut.data(), bytes, devOut, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (!WriteFile(yPath, hostOut.data(), hostOut.size())) {
        return -1;
    }

    printf("[OK] shape=%s, elements=%lld\n", shapeText, static_cast<long long>(elementCount));
    printf("[OK] 输出已写入：%s\n", yPath.c_str());

    // ---- 释放 ----
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclrtFree(devIn);
    aclrtFree(devOut);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
