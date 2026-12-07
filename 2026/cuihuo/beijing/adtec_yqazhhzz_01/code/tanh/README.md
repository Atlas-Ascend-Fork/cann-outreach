# tanh

提交团队: 先进数通
提交者: yqazhhzz


## 算子实现介绍

Host 侧用 ACL 管理设备内存并读入 8×2048 float32 数据，核间以 32B 对齐 unit做连续静态均分、核内按 1024 元素一 tile 循环搬入 UB 后调用内置 Tanh 计算再写回，最后与 np.tanh  标准做容差校验。
