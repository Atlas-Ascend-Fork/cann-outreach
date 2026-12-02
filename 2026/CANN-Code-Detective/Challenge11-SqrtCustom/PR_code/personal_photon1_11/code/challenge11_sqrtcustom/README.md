# challenge11_sqrtcustom

提交身份: 个人开发者
提交者: photongg


## 算子实现介绍

基于官方初始模板补全 Sqrt 算子，支持 float32/float16；按实际元素大小、AIV 核数和 UB 容量切分，使用 DataCopyPad 处理尾块。CANNJudge 提交 1531735：4/4 PASS，所有测试点输出错误占比 0.00%。已在指定 910B 服务器完成 CANN 9.1.0 算子编译。

## 单元测试

执行 `bash build.sh -u`，需要 CANN 和 tikicpulib。测试始终构建并运行 Host Tiling 与 Kernel  Kernel UT 的开关。离线环境可通过 `GTEST_SOURCE_DIR` 指定 GoogleTest 源码目录。
