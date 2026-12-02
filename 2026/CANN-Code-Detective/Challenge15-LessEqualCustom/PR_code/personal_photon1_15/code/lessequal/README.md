# lessequal

提交身份: 个人开发者
提交者: photongg


## 算子实现介绍

基于官方模板补全 LessEqual 算子，float32/float16 输入、单字节 bool 输出，使用 Compare + Select 数据通路并处理向量比较对齐、尾块和双缓冲。CANNJudge 1532104：2/2 PASS，输出错误占比均 0.00%；指定 910B 服务器 CANN 9.1.0 编译通过，18组实卡测试覆盖相等值、负数、非对齐长度和 NaN/Inf，全部无失配。

## 单元测试

执行 `bash build.sh -u`，需要 CANN 和 tikicpulib。测试始终构建并运行 Host Tiling 与 Kernel  Kernel UT 的开关。离线环境可通过 `GTEST_SOURCE_DIR` 指定 GoogleTest 源码目录。
