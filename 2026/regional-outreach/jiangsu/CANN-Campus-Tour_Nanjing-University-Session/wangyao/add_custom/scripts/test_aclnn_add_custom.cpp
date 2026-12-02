/**
 * @file test_aclnn_add_custom.cpp
 * @brief 通过 aclnn 单算子接口调用 AddCustom 的功能验证样例
 *
 * 前置条件：
 *   1. 已完成本工程编译，并安装自定义算子包（custom_opp_*.run）；
 *   2. 编译时链接 build_out/op_api 下的 libcust_opapi.so 与 aclnn 头文件；
 *   3. 数据由 scripts/gen_data.py 生成（x.bin / y.bin / shape.txt）。
 *
 * 用法：
 *   test_aclnn_add_custom <data_dir> [z_out.bin]
 *   默认输出文件为 <data_dir>/z.bin
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_add_custom.h"

namespace {

constexpr int32_t kDeviceId = 0;

#define CHECK_ACL(expr)                                                          \
    do {                                                                         \
        aclError _ret = (expr);                                                  \
        if (_ret != ACL_SUCCESS) {                                               \
            printf("[ERROR] %s failed, aclError = %d (%s:%d)\n", #expr,          \
                   static_cast<int>(_ret), __FILE__, __LINE__);                  \
            return -1;                                                           \
        }                                                                        \
    } while (0)

#define CHECK_TRUE(expr, msg)                                                    \
    do {                                                                         \
        if (!(expr)) {                                                           \
            printf("[ERROR] %s (%s:%d)\n", msg, __FILE__, __LINE__);             \
            return -1;                                                           \
        }                                                                        \
    } while (0)

bool ReadShape(const std::string &path, int64_t &n2, int64_t &n1)
{
    FILE *fp = fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        printf("[ERROR] open %s failed.\n", path.c_str());
        return false;
    }
    long long dim0 = 0;
    long long dim1 = 0;
    int ret = fscanf(fp, "%lld %lld", &dim0, &dim1);
    fclose(fp);
    if (ret != 2) {
        printf("[ERROR] parse shape file %s failed.\n", path.c_str());
        return false;
    }
    n2 = static_cast<int64_t>(dim0);
    n1 = static_cast<int64_t>(dim1);
    return true;
}

bool ReadBinary(const std::string &path, void *dst, size_t bytes)
{
    FILE *fp = fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        printf("[ERROR] open %s failed.\n", path.c_str());
        return false;
    }
    size_t readBytes = fread(dst, 1, bytes, fp);
    fclose(fp);
    if (readBytes != bytes) {
        printf("[ERROR] %s size mismatch: expect %zu bytes, got %zu bytes.\n", path.c_str(),
               bytes, readBytes);
        return false;
    }
    return true;
}

bool WriteBinary(const std::string &path, const void *src, size_t bytes)
{
    FILE *fp = fopen(path.c_str(), "wb");
    if (fp == nullptr) {
        printf("[ERROR] create %s failed.\n", path.c_str());
        return false;
    }
    size_t written = fwrite(src, 1, bytes, fp);
    fclose(fp);
    if (written != bytes) {
        printf("[ERROR] write %s failed.\n", path.c_str());
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc < 2) {
        printf("Usage: %s <data_dir> [z_out.bin]\n", argv[0]);
        return 1;
    }
    std::string dataDir = argv[1];
    std::string outFile = (argc >= 3) ? std::string(argv[2]) : dataDir + "/z.bin";

    int64_t n2 = 0;
    int64_t n1 = 0;
    CHECK_TRUE(ReadShape(dataDir + "/shape.txt", n2, n1), "read shape.txt failed");
    CHECK_TRUE(n2 > 0 && n1 > 0, "invalid shape, n2 and n1 must be positive");

    const int64_t totalLength = n2 * n1;
    const size_t bytes = static_cast<size_t>(totalLength) * sizeof(uint16_t);

    std::vector<uint16_t> hostX(static_cast<size_t>(totalLength));
    std::vector<uint16_t> hostY(static_cast<size_t>(totalLength));
    std::vector<uint16_t> hostZ(static_cast<size_t>(totalLength));
    CHECK_TRUE(ReadBinary(dataDir + "/x.bin", hostX.data(), bytes), "read x.bin failed");
    CHECK_TRUE(ReadBinary(dataDir + "/y.bin", hostY.data(), bytes), "read y.bin failed");

    printf("[INFO] shape = [%lld, %lld], total = %lld, dtype = float16\n",
           static_cast<long long>(n2), static_cast<long long>(n1),
           static_cast<long long>(totalLength));

    // 1. ACL 初始化
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(kDeviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 2. 申请 Device 内存并拷贝输入数据
    void *devX = nullptr;
    void *devY = nullptr;
    void *devZ = nullptr;
    CHECK_ACL(aclrtMalloc(&devX, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devY, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devZ, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(devX, bytes, hostX.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devY, bytes, hostY.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // 3. 构造 aclTensor（ND 连续布局，stride = {N1, 1}）
    int64_t shape[2] = {n2, n1};
    int64_t strides[2] = {n1, 1};
    aclTensor *x = aclCreateTensor(shape, 2, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, shape, 2, devX);
    aclTensor *y = aclCreateTensor(shape, 2, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, shape, 2, devY);
    aclTensor *z = aclCreateTensor(shape, 2, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, shape, 2, devZ);
    CHECK_TRUE(x != nullptr && y != nullptr && z != nullptr, "aclCreateTensor failed");

    // 4. 调用 aclnn 两段式接口
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    aclnnStatus aclnnRet = aclnnAddCustomGetWorkspaceSize(x, y, z, &workspaceSize, &executor);
    if (aclnnRet != ACLNN_SUCCESS) {
        printf("[ERROR] aclnnAddCustomGetWorkspaceSize failed, ret = %d\n", static_cast<int>(aclnnRet));
        return -1;
    }

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    aclnnRet = aclnnAddCustom(workspace, workspaceSize, executor, stream);
    if (aclnnRet != ACLNN_SUCCESS) {
        printf("[ERROR] aclnnAddCustom failed, ret = %d\n", static_cast<int>(aclnnRet));
        return -1;
    }
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 5. 拷回结果并落盘
    CHECK_ACL(aclrtMemcpy(hostZ.data(), bytes, devZ, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_TRUE(WriteBinary(outFile, hostZ.data(), bytes), "write output bin failed");
    printf("[INFO] output written to %s\n", outFile.c_str());

    // 6. 资源释放
    aclDestroyTensor(x);
    aclDestroyTensor(y);
    aclDestroyTensor(z);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFree(devX);
    aclrtFree(devY);
    aclrtFree(devZ);
    aclrtDestroyStream(stream);
    aclrtResetDevice(kDeviceId);
    aclFinalize();

    printf("[INFO] aclnnAddCustom executed successfully.\n");
    return 0;
}
