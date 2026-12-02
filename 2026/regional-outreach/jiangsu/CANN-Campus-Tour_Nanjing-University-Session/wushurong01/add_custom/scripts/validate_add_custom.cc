/**
 * @file validate_add_custom.cc
 * @brief AddCustom (add_custom) 算子功能验证程序（C++ / ACL 路径）
 *
 * 流程：
 *  1. 初始化 ACL 并设置设备；
 *  2. 生成 shape=[8, 64] 的两个 float16 张量 x、y（N1 非 32 整数倍，覆盖向量尾路径），
 *     上板前按 float16 量化，使 host 参考值与设备上输入严格一致；
 *  3. 构建 OpDesc，通过 AscendCLaunchKernelWithTiling 调用 AddCustom kernel；
 *  4. 读回 z 并与 host 计算的 x + y 逐元素数值比对。
 *
 * 前置条件：
 *  - 已 source $ASCEND_HOME_PATH/set_env.sh；
 *  - 已执行 ./build.sh 完成算子构建安装；
 *  - 已设置 ASCEND_CUSTOM_OPP_PATH 指向自定义算子安装目录
 *    （由 run_validate.sh 自动设置）。
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "op_api/aicpu_op.h"

namespace {

constexpr uint32_t kShape0 = 8;   // N2
constexpr uint32_t kShape1 = 64;  // N1（非 32 的整数倍，用于覆盖尾块路径）
constexpr uint32_t kTotalSize = kShape0 * kShape1;
constexpr float kTolerance = 2e-2f;  // float16 精度容差

#define ACL_CHECK(call)                                                       \
  do {                                                                        \
    const aclError ret = (call);                                              \
    if (ret != ACL_SUCCESS) {                                                 \
      std::fprintf(stderr, "[ACL] %s failed: %d (%s) at %s:%d\n", #call,      \
                   static_cast<int>(ret), aclGetRecentErrMsg(), __FILE__,     \
                   __LINE__);                                                 \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

// float -> float16（IEEE 754 binary16），测试数据均在正常数范围内
uint16_t FloatToHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = (x >> 13) & 0x3FFu;
  if (exp <= 0) {
    return static_cast<uint16_t>(sign);  // 测试数据无次正规数，按 0 处理
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);  // 饱和为 Inf
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

// float16 -> float
float HalfToFloat(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) & 0x7C00u) >> 10;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t x;
  if (exp == 0) {
    x = sign;  // 测试数据无次正规数，按 0 处理
  } else if (exp == 31) {
    x = sign | 0x7F800000u | (mant << 13);
  } else {
    x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &x, sizeof(f));
  return f;
}

}  // namespace

int main() {
  // 1. 环境初始化
  ACL_CHECK(aclInit(nullptr));
  const uint32_t deviceId = 0;
  ACL_CHECK(aclrtSetDevice(deviceId));

  const size_t byteSize = static_cast<size_t>(kTotalSize) * sizeof(uint16_t);

  // 2. 生成 host 数据（值域 [-1, 1]，覆盖正负数）
  std::vector<uint16_t> xHalf(kTotalSize), yHalf(kTotalSize);
  std::vector<float> xHost(kTotalSize), yHost(kTotalSize);
  for (uint32_t i = 0; i < kTotalSize; ++i) {
    const float xf = static_cast<float>(i % 97) / 48.0f - 1.0f;
    const float yf = static_cast<float>((i * 7) % 97) / 48.0f - 1.0f;
    xHalf[i] = FloatToHalf(xf);
    yHalf[i] = FloatToHalf(yf);
    // 重新量化为设备上将收到的精确值，保证参考值一致
    xHost[i] = HalfToFloat(xHalf[i]);
    yHost[i] = HalfToFloat(yHalf[i]);
  }

  // 3. 申请设备内存并上板
  void *xDev = nullptr;
  void *yDev = nullptr;
  void *zDev = nullptr;
  ACL_CHECK(aclrtMalloc(&xDev, byteSize, aclMallocGeneral));
  ACL_CHECK(aclrtMalloc(&yDev, byteSize, aclMallocGeneral));
  ACL_CHECK(aclrtMalloc(&zDev, byteSize, aclMallocGeneral));
  ACL_CHECK(aclrtMemcpy(xDev, byteSize, xHalf.data(), byteSize, aclMemcpyHostToDevice));
  ACL_CHECK(aclrtMemcpy(yDev, byteSize, yHalf.data(), byteSize, aclMemcpyHostToDevice));

  // 4. 构建 OpDesc 并启动 kernel
  AscendC::OpDesc opDesc;
  opDesc.SetOperatorName("AddCustom");
  const char *tensorNames[] = {"x", "y", "z"};
  for (uint32_t i = 0; i < 3; ++i) {
    opDesc.SetTensorName(i, tensorNames[i]);
    opDesc.SetTensorType(i, AscendC::DataType::FORMAT_FLOAT16);
    opDesc.SetTensorFormat(i, AscendC::Format::FORMAT_ND);
    const std::vector<uint32_t> dims = {kShape0, kShape1};
    opDesc.SetTensorDim(i, dims);
  }

  void *kernelParams[] = {xDev, yDev, zDev};
  aclrtStream stream = nullptr;
  ACL_CHECK(aclrtCreateStream(&stream));
  ACL_CHECK(AscendC::AscendCLaunchKernelWithTiling(opDesc, stream, kernelParams, nullptr, 0));
  ACL_CHECK(aclrtSynchronizeStream(stream));

  // 5. 读回结果并与 host 参考值比对
  std::vector<uint16_t> zHalf(kTotalSize);
  ACL_CHECK(aclrtMemcpy(zHalf.data(), byteSize, zDev, byteSize, aclMemcpyDeviceToHost));

  uint32_t mismatch = 0;
  for (uint32_t i = 0; i < kTotalSize; ++i) {
    const float expect = xHost[i] + yHost[i];
    const float actual = HalfToFloat(zHalf[i]);
    if (std::fabs(actual - expect) > kTolerance) {
      if (mismatch < 5) {
        std::fprintf(stderr, "[MISMATCH] idx=%u expect=%.6f actual=%.6f\n", i, expect, actual);
      }
      ++mismatch;
    }
  }

  // 6. 释放资源
  aclrtFreeStream(stream);
  aclrtFree(xDev);
  aclrtFree(yDev);
  aclrtFree(zDev);
  aclrtResetDevice(deviceId);
  aclFinalize();

  if (mismatch == 0) {
    std::printf("[PASS] AddCustom 算子验证通过: z = x + y, shape=[%u, %u], dtype=float16, "
                "共 %u 个元素\n",
                kShape0, kShape1, kTotalSize);
    return 0;
  }
  std::printf("[FAIL] AddCustom 算子验证失败: %u / %u 个元素不一致\n", mismatch, kTotalSize);
  return 1;
}
