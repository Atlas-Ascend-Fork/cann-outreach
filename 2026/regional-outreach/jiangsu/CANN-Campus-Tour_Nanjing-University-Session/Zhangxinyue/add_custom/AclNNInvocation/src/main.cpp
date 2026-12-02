// AclNNInvocation/src/main.cpp
// 通过 ACL 单算子接口调用 add_custom：加载算子包 -> 传入 x/y -> 写出 result.bin
#include "acl/acl.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#define CHECK_ACL(ret)                                                  \
    do {                                                                \
        if ((ret) != ACL_SUCCESS) {                                     \
            std::cerr << "ACL error at line " << __LINE__ << std::endl; \
            return 1;                                                   \
        }                                                               \
    } while (0)

namespace {
constexpr int64_t N2 = 16;
constexpr int64_t N1 = 2048;
constexpr uint64_t ELEM_NUM = N2 * N1; // 与 gen_data.py 中 SHAPE 保持一致
constexpr uint64_t BYTE_NUM = ELEM_NUM * sizeof(uint16_t); // float16

bool ReadFile(const std::string &path, size_t size, void *buf)
{
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        return false;
    }
    f.read(reinterpret_cast<char *>(buf), size);
    return f.gcount() == static_cast<std::streamsize>(size);
}

bool WriteFile(const std::string &path, size_t size, const void *buf)
{
    std::ofstream f(path, std::ios::binary);
    if (!f.is_open()) {
        return false;
    }
    f.write(reinterpret_cast<const char *>(buf), size);
    return true;
}
} // namespace

int main(int argc, char **argv)
{
    // 算子包目录：由 build.sh 生成，包含 host 侧注册库
    std::string opModelDir = (argc > 1) ? argv[1] : "../build_out";

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 1. 加载自定义算子包（单算子模型目录）
    CHECK_ACL(aclopSetModelDir(opModelDir.c_str()));

    // 2. host 内存读入输入数据
    std::vector<uint16_t> xHost(ELEM_NUM), yHost(ELEM_NUM);
    if (!ReadFile("x.bin", BYTE_NUM, xHost.data()) ||
        !ReadFile("y.bin", BYTE_NUM, yHost.data())) {
        std::cerr << "read x.bin/y.bin failed, run gen_data.py first" << std::endl;
        return 1;
    }

    // 3. 申请 device 内存并拷入
    void *xDev = nullptr, *yDev = nullptr, *zDev = nullptr;
    CHECK_ACL(aclrtMalloc(&xDev, BYTE_NUM, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMalloc(&yDev, BYTE_NUM, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMalloc(&zDev, BYTE_NUM, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMemcpy(xDev, BYTE_NUM, xHost.data(), BYTE_NUM, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(yDev, BYTE_NUM, yHost.data(), BYTE_NUM, ACL_MEMCPY_HOST_TO_DEVICE));

    // 4. 构造 tensor 描述与输入输出数组（shape [N2, N1]，ND，float16）
    aclTensorDesc *inDesc = aclCreateTensorDesc(ACL_FLOAT16, 2, nullptr, ACL_FORMAT_ND);
    aclTensorDesc *outDesc = aclCreateTensorDesc(ACL_FLOAT16, 2, nullptr, ACL_FORMAT_ND);
    aclDataBuffer *inBuf[2] = {nullptr, nullptr};
    aclDataBuffer *outBuf[1] = {nullptr};
    inBuf[0] = aclCreateDataBuffer(xDev, BYTE_NUM);
    inBuf[1] = aclCreateDataBuffer(yDev, BYTE_NUM);
    outBuf[0] = aclCreateDataBuffer(zDev, BYTE_NUM);

    // 5. 执行算子
    //    注意：2 维 shape 通过 aclSetTensorDescDims 逐维设置
    int64_t dims[2] = {N2, N1};
    aclSetTensorDescDims(outDesc, 2, dims);
    aclSetTensorDescDims(inDesc, 2, dims);
    CHECK_ACL(aclopExecuteV2("add_custom", 2, inBuf, inDesc, 1, outBuf, outDesc, nullptr, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 6. 拷回结果并写出
    std::vector<uint16_t> zHost(ELEM_NUM);
    CHECK_ACL(aclrtMemcpy(zHost.data(), BYTE_NUM, zDev, BYTE_NUM, ACL_MEMCPY_DEVICE_TO_HOST));
    if (!WriteFile("result.bin", BYTE_NUM, zHost.data())) {
        std::cerr << "write result.bin failed" << std::endl;
        return 1;
    }
    std::cout << "add_custom executed, result.bin written" << std::endl;

    // 7. 释放资源
    aclDestroyDataBuffer(inBuf[0]);
    aclDestroyDataBuffer(inBuf[1]);
    aclDestroyDataBuffer(outBuf[0]);
    aclDestroyTensorDesc(inDesc);
    aclDestroyTensorDesc(outDesc);
    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(zDev);
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(0));
    CHECK_ACL(aclFinalize());
    return 0;
}
