# op_01_sub

提交团队: 中电鸿信信息科技有限公司
提交者: 徐声健


## 算子实现介绍

host 侧 run_kernel 按 z=x-y、形状 (8,2048)、数据类型（fp32/fp16）计算 tiling，把总元素数 16384 按可用核数均分并按 32B 对齐，然后启动核函数 sub_custom；核内 KernelSub 用 TPipe 加 VECIN/VECOUT 双缓冲队列，循环执行 DataCopy 把 x、y 分块从 GM 搬进 UB、调用 AscendC::Sub 计算、再把 z 搬回 GM，尾核/尾块用 min
截断防止越界，精度上无累加、只需保证输入与计算类型一致即可。
