# exercises

提交身份: 个人开发者
提交者: photongg


## 算子实现介绍

基于官方模板实现 LeakyReLU，支持 float32/float16 和 negative_slope 属性，按 AIV 核数及 UB 容量分块，DataCopyPad 处理尾块。CANNJudge 1531964：2/2 PASS，输出错误占比均 0.00%；指定 910B 服务器 CANN 9.1.0 编译通过，26组实卡测试覆盖两种数据类型、非对齐长度及多种斜率，全部无失配。

## 单元测试

执行 `bash build.sh -u`，需要 CANN 和 tikicpulib。测试始终构建并运行 Host Tiling 与 Kernel  Kernel UT 的开关。离线环境可通过 `GTEST_SOURCE_DIR` 指定 GoogleTest 源码目录。
