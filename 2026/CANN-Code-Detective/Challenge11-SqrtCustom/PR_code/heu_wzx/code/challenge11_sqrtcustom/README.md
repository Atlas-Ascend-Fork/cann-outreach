# challenge11_sqrtcustom

提交团队: 哈尔滨工程大学
提交者: 王子旭


## 算子实现介绍

算子按输入元素总数做核间大小核切分，单核内按 UB 容量计算分块大小循环迭代；float 直接调用 Sqrt 接口按元素开方，half 先 Cast 转 float 计算后再转回，x/y 双缓冲流水搬运。
