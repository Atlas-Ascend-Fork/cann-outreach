# challenge11_sqrtcustom

提交团队: 上海杉达学院
提交者: nebulamiao


## 算子实现介绍

多核切分：blockFactor 按 32B 对齐、每核至少 1024 个元素；UB 每轮 ubFactor 个元素，DataCopyPad 处理非对齐尾块；Sqrt 指令 + CopyIn/Compute/CopyOut 三段式 + 双缓冲(BUFFER_NUM=2)。
