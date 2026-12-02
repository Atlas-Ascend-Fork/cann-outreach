/**
 * @file    test_add_custom.cpp
 * @brief   add_custom 算子端到端验证程序（ACL C++ 单算子接口）
 *
 * 验证流程：
 *   1. aclnnInit / aclrtSetDevice / 创建 stream；
 *   2. Host 侧生成 2 维 float16 张量 x、y，shape [8, 2048]
 *      （总元素数 16384，需满足 Tiling 约束：
 *        NUM_BLOCKS(8) * tileNum(8) * BUFFER_NUM(2) * STATIC_TILE_LENGTH(128)）；
 *   3. 拷贝到设备侧，创建 aclTensor，调用
 *      aclnnAddCustomGetWorkspaceSize / aclnnAddCustom 两段式接口；
 *   4. 结果拷回 Host，与 CPU 参考结果 z = x + y 逐元素比对；
 *   5. 输出 "test pass" / "test failed" 并释放全部资源。
 *
 * 编译运行（详见 run_test.sh）：
 *   g++ -std=c++17 -o test_add_custom test_add_custom.cpp \
 *       -I${ASCEND_HOME_PATH}/include \
 *       -I${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/include \
 *       -L${ASCEND_HOME_PATH}/lib64 \
 *       -L${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib \
 *       -lacl_rt -lacl_op_compiler -lcust_opapi -lpthread \
 *       -Wl,-rpath,${ASCEND_HOME_PATH}/lib64 \
 *       -Wl,-rpath,${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib
 *   ./test_add_custom [deviceId]
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_add_custom.h"

#define CHECK_ACL(call)                                                             \
    do {                                                                            \
        aclnnStatus status_ = (call);                                               \
        if (status_ != ACL_SUCCESS) {                                               \
            printf("[FAIL] ACL error %d at %s:%d\n", static_cast<int>(status_),     \
                   __FILE__, __LINE__);                                             \
            return 1;                                                               \
        }                                                                           \
    } while (0)

#define CHECK_RTL(call)                                                             \
    do {                                                                            \
        aclError err_ = (call);                                                     \
        if (err_ != ACL_SUCCESS) {                                                  \
            printf("[FAIL] ACL RT error %d at %s:%d\n", static_cast<int>(err_),     \
                   __FILE__, __LINE__);                                             \
            return 1;                                                               \
        }                                                                           \
    } while (0)

// 测试 shape：2 维 [N2, N1]，总元素数 = 8 * 2048 = 16384，
// 满足 Tiling 约束 NUM_BLOCKS(8) * tileNum(8) * BUFFER_NUM(2) * STATIC_TILE_LENGTH(128)
static const std::vector<int64_t> kShape = {8, 2048};

int main(int argc, char **argv)
{
    const int32_t deviceId = (argc > 1) ? static_cast<int32_t>(std::atoi(argv[1])) : 0;

    // 1. 初始化 ACL 与运行时环境
    CHECK_ACL(aclnnInit(nullptr));
    CHECK_RTL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_RTL(aclrtCreateStream(&stream));

    const int64_t count = kShape[0] * kShape[1];
    const size_t bufferSize = static_cast<size_t>(count) * sizeof(aclFloat16);

    // 2. 生成 Host 侧输入数据
    //    取整数值（范围 [-50, 49]），保证 float16 加法结果精确，便于逐元素精确比对
    std::vector<aclFloat16> xHost(count), yHost(count), zHost(count);
    for (int64_t i = 0; i < count; ++i) {
        xHost[i] = aclFloatToFloat16(static_cast<float>((i * 3) % 100 - 50));
        yHost[i] = aclFloatToFloat16(static_cast<float>((i * 7) % 100 - 50));
        zHost[i] = aclFloatToFloat16(0.0f);
    }

    // 3. 申请设备内存并拷贝输入
    void *xDev = nullptr;
    void *yDev = nullptr;
    void *zDev = nullptr;
    CHECK_RTL(aclrtMalloc(&xDev, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_RTL(aclrtMalloc(&yDev, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_RTL(aclrtMalloc(&zDev, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_RTL(aclrtMemcpy(xDev, bufferSize, xHost.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_RTL(aclrtMemcpy(yDev, bufferSize, yHost.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 4. 创建 aclTensor（视图/存储 shape 一致，ND 格式，float16）
    aclTensor *xTensor =
        aclCreateTensor(kShape.data(), kShape.size(), ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND,
                        kShape.data(), kShape.size(), xDev);
    aclTensor *yTensor =
        aclCreateTensor(kShape.data(), kShape.size(), ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND,
                        kShape.data(), kShape.size(), yDev);
    aclTensor *zTensor =
        aclCreateTensor(kShape.data(), kShape.size(), ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND,
                        kShape.data(), kShape.size(), zDev);
    if (xTensor == nullptr || yTensor == nullptr || zTensor == nullptr) {
        printf("[FAIL] aclCreateTensor failed\n");
        return 1;
    }

    // 5. 两段式调用：先获取 workspace 大小与执行器，再执行算子
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CHECK_ACL(aclnnAddCustomGetWorkspaceSize(xTensor, yTensor, zTensor, &workspaceSize, &executor));
    void *workspaceDev = nullptr;
    if (workspaceSize > 0) {
        CHECK_RTL(aclrtMalloc(&workspaceDev, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK_ACL(aclnnAddCustom(workspaceDev, workspaceSize, executor, stream));
    CHECK_RTL(aclrtSynchronizeStream(stream));

    // 6. 结果拷回 Host
    CHECK_RTL(aclrtMemcpy(zHost.data(), bufferSize, zDev, bufferSize, ACL_MEMCPY_DEVICE_TO_HOST));

    // 7. 与 CPU 参考结果 z = x + y 逐元素比对
    bool pass = true;
    for (int64_t i = 0; i < count; ++i) {
        const float expected = aclFloat16ToFloat(xHost[i]) + aclFloat16ToFloat(yHost[i]);
        const float actual = aclFloat16ToFloat(zHost[i]);
        if (actual != expected) {
            printf("[FAIL] mismatch at index %lld: expected %f, got %f\n",
                   static_cast<long long>(i), expected, actual);
            pass = false;
            break;
        }
    }
    if (pass) {
        printf("shape = [%lld, %lld], dtype = float16, format = ND, count = %lld\n",
               static_cast<long long>(kShape[0]), static_cast<long long>(kShape[1]),
               static_cast<long long>(count));
        printf("test pass\n");
    } else {
        printf("test failed\n");
    }

    // 8. 释放全部资源
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(zTensor);
    aclDestroyAclOpExecutor(executor);
    if (workspaceDev != nullptr) {
        aclrtFree(workspaceDev);
    }
    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(zDev);
    CHECK_RTL(aclrtDestroyStream(stream));
    CHECK_RTL(aclrtResetDevice(deviceId));
    aclnnFinalize();

    return pass ? 0 : 1;
}
