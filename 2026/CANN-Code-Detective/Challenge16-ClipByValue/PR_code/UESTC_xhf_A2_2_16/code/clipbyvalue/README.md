# clipbyvalue

提交团队: 电子科技大学
提交者: xhf_A2_2


## 算子实现介绍

Ascend C 实现同形三输入 ClipByValue，支持 float16 和 float32。按 32 字节对齐分核，UB 每轮至多 512 元素，三个输入与输出均使用双缓冲。先 Min 后 Max，复用输出缓冲，非对齐尾块使用 DataCopyPad。CANNJudge 提交 1683338，2/2 PASS，精度均为 100%。AI 协助：OpenAI Codex 根据官方模板辅助实现及验证。

## 单元测试

加载 CANN 环境并设置本地 GoogleTest 源码路径 GTEST_SOURCE_DIR 后，运行 bash build.sh -u 执行 Host UT。

使用 ENABLE_INNER_KERNEL_UT=ON bash build.sh -u 同时运行依赖 tikicpulib 的 Kernel CPU UT。脚本会生成样例数据并核验输出，内核 UT 另覆盖多核非对齐尾块。
