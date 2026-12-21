/**
 * @file aclnn_add_custom.cpp
 * @brief add_custom 算子的 aclnn 单算子调用程序（端到端验证用）
 *
 * 流程：
 *   1. 读取 input_x.bin / input_y.bin（float16、ND、行主序、形状 [N2, N1]）；
 *   2. 在 Device 侧申请内存并构造 aclTensor；
 *   3. 调用 aclnnAddCustom 执行 z = x + y；
 *   4. 把结果回拷并写成 output_z.bin，交由 scripts/verify_result.py 比对。
 *
 * 编译（需已 source CANN 环境变量，且已安装本算子包）：
 *   g++ -std=c++17 aclnn_add_custom.cpp -o aclnn_add_custom \
 *       -I${CANN_PATH}/include \
 *       -I<aclnn 头文件所在目录>            \
 *       -L${CANN_PATH}/lib64                \
 *       -L<libcust_opapi.so 所在目录>       \
 *       -lcust_opapi -lascendcl
 *
 * 用法：
 *   ./aclnn_add_custom input_x.bin input_y.bin output_z.bin [N2] [N1]
 *   N2 / N1 缺省为 8 / 2048（与 scripts/gen_data.py 的默认值一致）。
 */

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_add_custom.h"

namespace {

// float16 元素在内存中占 2 字节，用 uint16_t 承载原始位模式，避免 Host 侧依赖半精度类型。
constexpr size_t HALF_BYTES = 2U;
constexpr int32_t DEVICE_ID = 0;

/** @brief 打印错误并退出 */
void Fail(const char *api, int32_t ret)
{
    std::cerr << "[ERROR] " << api << " 调用失败, ret = " << ret << std::endl;
    std::exit(1);
}

/** @brief acl 接口统一错误检查 */
void CheckAcl(aclError ret, const char *api)
{
    if (ret != ACL_SUCCESS) {
        Fail(api, ret);
    }
}

/** @brief aclnn 接口统一错误检查 */
void CheckAclnn(aclnnStatus ret, const char *api)
{
    if (ret != ACL_SUCCESS) {
        Fail(api, static_cast<int32_t>(ret));
    }
}

/** @brief 读取整个二进制文件到内存（按字节） */
std::vector<char> ReadFile(const std::string &path)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input.is_open()) {
        std::cerr << "[ERROR] 无法打开文件: " << path << std::endl;
        std::exit(1);
    }
    const std::streamsize size = input.tellg();
    input.seekg(0, std::ios::beg);

    std::vector<char> buffer(static_cast<size_t>(size));
    if (size > 0 && !input.read(buffer.data(), size)) {
        std::cerr << "[ERROR] 读取文件失败: " << path << std::endl;
        std::exit(1);
    }
    return buffer;
}

/** @brief 将内存数据写入文件 */
void WriteFile(const std::string &path, const char *data, size_t size)
{
    std::ofstream output(path, std::ios::binary);
    if (!output.is_open()) {
        std::cerr << "[ERROR] 无法创建文件: " << path << std::endl;
        std::exit(1);
    }
    output.write(data, static_cast<std::streamsize>(size));
    if (!output.good()) {
        std::cerr << "[ERROR] 写入文件失败: " << path << std::endl;
        std::exit(1);
    }
}

}  // namespace

int main(int argc, char *argv[])
{
    if (argc < 4) {
        std::cerr << "usage: " << argv[0]
                  << " <input_x.bin> <input_y.bin> <output_z.bin> [N2] [N1]" << std::endl;
        return 1;
    }
    const std::string inputXPath = argv[1];
    const std::string inputYPath = argv[2];
    const std::string outputZPath = argv[3];
    const int64_t n2 = (argc > 4) ? std::atoll(argv[4]) : 8;
    const int64_t n1 = (argc > 5) ? std::atoll(argv[5]) : 2048;
    if ((n2 <= 0) || (n1 <= 0)) {
        std::cerr << "[ERROR] 形状非法: [" << n2 << ", " << n1 << "]" << std::endl;
        return 1;
    }

    // ------------------------------------------------------------------
    // 1. 读取输入数据并校验大小
    // ------------------------------------------------------------------
    const size_t elementCount = static_cast<size_t>(n2) * static_cast<size_t>(n1);
    const size_t dataBytes = elementCount * HALF_BYTES;

    std::vector<char> hostX = ReadFile(inputXPath);
    std::vector<char> hostY = ReadFile(inputYPath);
    if ((hostX.size() != dataBytes) || (hostY.size() != dataBytes)) {
        std::cerr << "[ERROR] 输入数据长度与形状不匹配，期望 " << dataBytes
                  << " 字节，实际 x=" << hostX.size() << " y=" << hostY.size() << std::endl;
        return 1;
    }

    // ------------------------------------------------------------------
    // 2. 初始化 acl 运行时
    // ------------------------------------------------------------------
    CheckAcl(aclInit(nullptr), "aclInit");
    CheckAcl(aclrtSetDevice(DEVICE_ID), "aclrtSetDevice");

    aclrtStream stream = nullptr;
    CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");

    // ------------------------------------------------------------------
    // 3. 申请 Device 内存并拷贝输入
    // ------------------------------------------------------------------
    void *xDevice = nullptr;
    void *yDevice = nullptr;
    void *zDevice = nullptr;
    CheckAcl(aclrtMalloc(&xDevice, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(x)");
    CheckAcl(aclrtMalloc(&yDevice, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(y)");
    CheckAcl(aclrtMalloc(&zDevice, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(z)");

    CheckAcl(aclrtMemcpy(xDevice, dataBytes, hostX.data(), dataBytes,
                         ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy(x)");
    CheckAcl(aclrtMemcpy(yDevice, dataBytes, hostY.data(), dataBytes,
                         ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy(y)");

    // ------------------------------------------------------------------
    // 4. 构造 aclTensor：2 维 [N2, N1]，float16，ND 格式
    // ------------------------------------------------------------------
    int64_t shape[2] = {n2, n1};
    int64_t strides[2] = {n1, 1};  // 行主序，单位：元素

    aclTensor *xTensor = aclCreateTensor(shape, 2, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND,
                                         shape, 2, xDevice);
    aclTensor *yTensor = aclCreateTensor(shape, 2, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND,
                                         shape, 2, yDevice);
    aclTensor *zTensor = aclCreateTensor(shape, 2, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND,
                                         shape, 2, zDevice);
    if ((xTensor == nullptr) || (yTensor == nullptr) || (zTensor == nullptr)) {
        std::cerr << "[ERROR] aclCreateTensor 失败" << std::endl;
        return 1;
    }

    // ------------------------------------------------------------------
    // 5. 调用单算子 API：aclnnAddCustom
    // ------------------------------------------------------------------
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CheckAclnn(aclnnAddCustomGetWorkspaceSize(xTensor, yTensor, zTensor, &workspaceSize, &executor),
               "aclnnAddCustomGetWorkspaceSize");

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CheckAcl(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST),
                 "aclrtMalloc(workspace)");
    }
    CheckAclnn(aclnnAddCustom(workspace, workspaceSize, executor, stream), "aclnnAddCustom");
    CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    // ------------------------------------------------------------------
    // 6. 回拷结果并写文件
    // ------------------------------------------------------------------
    std::vector<char> hostZ(dataBytes);
    CheckAcl(aclrtMemcpy(hostZ.data(), dataBytes, zDevice, dataBytes,
                         ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy(z)");
    WriteFile(outputZPath, hostZ.data(), dataBytes);

    std::cout << "[OK] 算子执行完成: shape=[" << n2 << ", " << n1 << "], float16, "
              << elementCount << " elements" << std::endl;
    std::cout << "[OK] 结果已写入: " << outputZPath << std::endl;

    // ------------------------------------------------------------------
    // 7. 资源释放
    // ------------------------------------------------------------------
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(zTensor);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFree(xDevice);
    aclrtFree(yDevice);
    aclrtFree(zDevice);
    aclrtDestroyStream(stream);
    aclrtResetDevice(DEVICE_ID);
    aclFinalize();
    return 0;
}
