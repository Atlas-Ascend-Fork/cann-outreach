/*
 * add_custom Kernel 头文件
 * 算子名称: add_custom
 * 功能: z = x + y (逐元素加法, float16, ND, 2D)
 */
#ifndef ADD_CUSTOM_KERNEL_H
#define ADD_CUSTOM_KERNEL_H

#include "kernel_operator.h"

namespace add_custom {

// Kernel 类: 使用 Ascend C 编写
class AddCustomKernel {
public:
    // 构造函数
    AddCustomKernel() {}

    // 析构函数
    ~AddCustomKernel() {}

    // Kernel 入口函数
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint64_t total_count, uint32_t core_num, uint32_t repeat_times) {
        // 设置输入输出 GM 地址
        x_gm.SetGlobalBuffer((__half *)x, total_count);
        y_gm.SetGlobalBuffer((__half *)y, total_count);
        z_gm.SetGlobalBuffer((__half *)z, total_count);

        // 根据核编号计算偏移
        uint32_t core_idx = GetBlockIdx();
        uint64_t offset = static_cast<uint64_t>(core_idx) * core_num;

        // 计算本核处理的数据量
        uint64_t remaining = total_count - offset;
        uint64_t this_core_count = (remaining < static_cast<uint64_t>(core_num))
                                    ? remaining
                                    : static_cast<uint64_t>(core_num);

        // 输入输出 LocalTiling
        x_local.SetGlobalBuffer(x_gm.GetBuffer() + offset, this_core_count);
        y_local.SetGlobalBuffer(y_gm.GetBuffer() + offset, this_core_count);
        z_local.SetGlobalBuffer(z_gm.GetBuffer() + offset, this_core_count);
    }

    // 逐元素加法计算
    __aicore__ inline void Process() {
        // 直接对 Local 数据进行加法
        for (int i = 0; i < this_core_count; ++i) {
            z_local.SetValue(i, x_local.GetValue(i) + y_local.GetValue(i));
        }
    }

private:
    // GM 全局内存
    GlobalTensor<__half> x_gm;
    GlobalTensor<__half> y_gm;
    GlobalTensor<__half> z_gm;

    // Local 本地内存 (实际使用时需要通过 TBuf 分配)
    LocalTensor<__half> x_local;
    LocalTensor<__half> y_local;
    LocalTensor<__half> z_local;

    uint64_t this_core_count = 0;
};

}  // namespace add_custom

#endif  // ADD_CUSTOM_KERNEL_H