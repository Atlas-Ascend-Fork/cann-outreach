/**
 * add_custom_cpu.cpp
 * add_custom 算子 AI CPU 回退实现（独立编译单元）。
 *
 * 当算子运行在 CPU 上（或 NPU 不可用回退到 CPU）时，
 * 由 AI CPU 框架调度此类执行 z = x + y。
 */
#include "add_custom_cpu.h"
#include "acl/acl.h"

#include <cstdint>

namespace add_custom {

AddCustomCpuKernel::AddCustomCpuKernel() = default;
AddCustomCpuKernel::~AddCustomCpuKernel() = default;

AicpuStatus AddCustomCpuKernel::Init(const AicpuOpContext &ctx) {
    // CPU 实现无需额外初始化。
    return AICPU_OK;
}

AicpuStatus AddCustomCpuKernel::Process(const AicpuOpContext &ctx) {
    auto *x = ctx.GetInputAddress(0);
    auto *y = ctx.GetInputAddress(1);
    auto *z = ctx.GetOutputAddress(0);
    auto *xDesc = ctx.GetInputDesc(0);
    auto *yDesc = ctx.GetInputDesc(1);
    if (x == nullptr || y == nullptr || z == nullptr || xDesc == nullptr || yDesc == nullptr) {
        return AICPU_ERR;
    }
    if (xDesc->GetShapeSize() != yDesc->GetShapeSize()) {
        return AICPU_ERR; // x、y Shape 必须一致
    }

    uint64_t elems = xDesc->GetShapeSize(); // N2 * N1
    auto *xHalf = static_cast<aclHalf *>(x);
    auto *yHalf = static_cast<aclHalf *>(y);
    auto *zHalf = static_cast<aclHalf *>(z);
    for (uint64_t i = 0; i < elems; ++i) {
        zHalf[i] = xHalf[i] + yHalf[i];
    }
    return AICPU_OK;
}

} // namespace add_custom