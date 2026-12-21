# op_01_sub

提交团队: 浙江工业大学
提交者: gcw_fS6IDp0N


## 算子实现介绍

sub 是逐元素矢量减法算子，计算 z = x - y，输入 x、y 与输出 z 形状一致，采用 kernel 直调范式实现：不走自定义算子工程（无 op_host/op_kernel 分层、无 tiling 编译产物），而是在单个 kernel.asc 中同时给出设备侧核函数与 host 侧 run_kernel 启动函数
