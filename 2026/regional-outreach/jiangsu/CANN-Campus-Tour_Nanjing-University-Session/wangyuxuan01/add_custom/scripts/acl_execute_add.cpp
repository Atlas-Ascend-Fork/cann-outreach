// ==============================================================================
// add_custom 算子 ACL 执行程序（用于验证）
// 流程: acl 初始化 -> 加载算子库 -> 申请设备内存并拷入 x/y -> aclopExecuteV2
//       执行算子 -> 拷回结果写 result.bin -> 资源去初始化
// 用法: ./add_custom_test <x.bin> <y.bin> <result.bin> <numel>
// ==============================================================================
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

#include <dlfcn.h>

#include "acl/acl.h"
#include "acl/ops/acl_opexec.h"

namespace {

std::vector<char> ReadFile(const std::string& path)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        std::cerr << "[ERROR] cannot open file: " << path << std::endl;
        exit(1);
    }
    std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<char> data(size);
    f.read(data.data(), size);
    return data;
}

void WriteFile(const std::string& path, const void* data, size_t size)
{
    std::ofstream f(path, std::ios::binary);
    f.write(static_cast<const char*>(data), size);
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 5) {
        std::cout << "usage: " << argv[0] << " <x.bin> <y.bin> <result.bin> <numel>" << std::endl;
        return 1;
    }
    const std::string xFile = argv[1];
    const std::string yFile = argv[2];
    const std::string outFile = argv[3];
    const int64_t numel = std::atoll(argv[4]);
    const int64_t byteSize = numel * sizeof(uint16_t);  // float16

    // 1. ACL 初始化
    aclError ret = aclInit(nullptr);
    ret = aclrtSetDevice(0);
    aclrtContext context;
    ret = aclrtCreateContext(&context, 0);
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);

    // 2. 加载 Host 侧算子库（算子原型与 tiling 注册）
    void* opHandle = dlopen("libadd_custom.so", RTLD_NOW | RTLD_GLOBAL);
    if (opHandle == nullptr) {
        std::cerr << "[ERROR] dlopen libadd_custom.so failed: " << dlerror() << std::endl;
        return 1;
    }

    // 3. 读入输入数据
    std::vector<char> xHost = ReadFile(xFile);
    std::vector<char> yHost = ReadFile(yFile);

    // 4. 申请设备内存并拷入
    void* xDev = nullptr;
    void* yDev = nullptr;
    void* zDev = nullptr;
    ret = aclrtMalloc(&xDev, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclrtMalloc(&yDev, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclrtMalloc(&zDev, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclrtMemcpy(xDev, byteSize, xHost.data(), byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    ret = aclrtMemcpy(yDev, byteSize, yHost.data(), byteSize, ACL_MEMCPY_HOST_TO_DEVICE);

    // 5. 构造张量描述（float16, 2 维 ND）
    int64_t dims[2] = {0, 0};
    // 将元素总数按 2 维展开：默认 [4, 16]，可按 numel/16 自适应
    dims[0] = numel / 16;
    dims[1] = 16;

    aclTensorDesc* xDesc = aclCreateTensorDesc(ACL_FLOAT16, 2, dims, ACL_FORMAT_ND);
    aclTensorDesc* yDesc = aclCreateTensorDesc(ACL_FLOAT16, 2, dims, ACL_FORMAT_ND);
    aclTensorDesc* zDesc = aclCreateTensorDesc(ACL_FLOAT16, 2, dims, ACL_FORMAT_ND);

    aclDataBuffer* xBuf = aclCreateDataBuffer(xDev, byteSize);
    aclDataBuffer* yBuf = aclCreateDataBuffer(yDev, byteSize);
    aclDataBuffer* zBuf = aclCreateDataBuffer(zDev, byteSize);

    aclTensorDesc* inDescs[2] = {xDesc, yDesc};
    aclDataBuffer* inBufs[2] = {xBuf, yBuf};
    aclTensorDesc* outDescs[1] = {zDesc};
    aclDataBuffer* outBufs[1] = {zBuf};

    // 6. 执行算子
    const char* opType = "add_custom";
    ret = aclopExecuteV2(opType, 2, inDescs, inBufs, 1, outDescs, outBufs, nullptr, stream);
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[ERROR] aclopExecuteV2 failed, ret = " << ret << std::endl;
        return ret;
    }

    // 7. 拷回结果
    std::vector<char> zHost(byteSize);
    ret = aclrtMemcpy(zHost.data(), byteSize, zDev, byteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(outFile, zHost.data(), byteSize);
    std::cout << "[INFO] result written to " << outFile << std::endl;

    // 8. 资源释放与去初始化
    aclDestroyDataBuffer(xBuf);
    aclDestroyDataBuffer(yBuf);
    aclDestroyDataBuffer(zBuf);
    aclDestroyTensorDesc(xDesc);
    aclDestroyTensorDesc(yDesc);
    aclDestroyTensorDesc(zDesc);
    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(zDev);
    dlclose(opHandle);
    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
