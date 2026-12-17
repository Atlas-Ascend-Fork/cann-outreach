# addcmul

提交团队: 福州大学
提交者: 韩化勇


## 算子实现介绍

Addcmul算子实现公式为 `y = input + value * x1 * x2`，支持FP32和FP16类型的ND格式输入。Host侧根据输入元素总数、实际可用AIV核数和UB容量动态完成Tiling，采用256B粒度划分任务，并通过每核约3072个元素的策略确定目标核数。Kernel侧对无尾块的整Tile场景使用静态UB布局，三路输入分别通过MTE2从GM搬运到UB，Vector完成乘法和加法计算，最后通过MTE3将结果写回GM。FP16输入先转换为FP32进行中间计算，计算完成后再转换回FP16，保证计算精度。MTE2与Vector之间、Vector与MTE3之间使用硬件事件进行流水同步，减少TQue队列管理开销。对于非32B对齐尾块或多Tile场景，回退到TQue和DataCopyPad路径，保证所有合法输入形状均能正确处理。

## 验证

加载 CANN 环境后，在算子目录执行 `bash build.sh -j4 -u` 运行 Host Tiling UT。设置 `ENABLE_INNER_KERNEL_UT=ON` 可一并运行 FP32 和 FP16 的 CPU Kernel UT。可通过 `SOC_VERSION=Ascend910B2` 指定 UT 模拟库的 SoC。

执行 `DEVICE_ID=0 bash build.sh -j4 -e` 构建算子并运行 ACLNN 样例，覆盖 FP32 和 FP16 的整块输入，以及 FP16 的非对齐尾块。
