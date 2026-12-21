# op_01_sub

提交团队: 浙江工业大学
提交者: 沈韩冰


## 算子实现介绍

整体实现复用了 add_custom 的 Vector 直调结构，差异集中在三点：计算 API 由 Add 换成 Sub；切核改为由 availableCoreNum 驱动并显式处理尾核与非对齐尾块；run_kernel 严格从 info_x.tensors[0] 推导 shape 与 dtype，支持 float16 与 float32 两种数据类型。
