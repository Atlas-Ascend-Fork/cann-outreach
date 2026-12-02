# addcmul

提交身份: 个人开发者
提交者: photongg


## 算子实现介绍

实现 Addcmul：y = input + value * x1 * x2。采用三条输入队列、双缓冲、多核对齐切分和 DataCopyPad 尾部处理；支持 float32 / float16，float16 在 float32 中完成中间计算后一次舍入。CANNJudge 提交 1530629 已通过 2/2 测试点（错误占比均为 0%）。在 Ascend 910B、CANN 9.1.0 上补充 18 组不同尺寸真机数值验证，覆盖 1 至 1048579 个元素，全部通过。开发过程使用 AI 辅助实现、排错和测试。

## 单元测试

执行 `bash build.sh -u`，需要 CANN 和 tikicpulib。测试始终构建并运行 Host Tiling 与 Kernel  Kernel UT 的开关。离线环境可通过 `GTEST_SOURCE_DIR` 指定 GoogleTest 源码目录。
