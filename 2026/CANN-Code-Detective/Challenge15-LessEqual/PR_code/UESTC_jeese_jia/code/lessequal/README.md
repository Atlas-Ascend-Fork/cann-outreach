# lessequal

提交团队: 电子科技大学
提交者: jeese_jia


## 算子实现介绍

LessEqual 算子实现介绍
功能
LessEqual 是一个逐元素比较算子，计算 y = (x1 &lt;= x2)：

输入：x1、x2，支持 float 和 float16，形状一致，格式为 ND
输出：y，bool 类型（1 字节/元素），形状与输入一致
目标平台：Ascend 910B
这是该练习系列中首个输出类型与输入不同的算子，因此数据通路相比逐元素算术类算子更复杂。

实现结构
算子按 Ascend C 标准工程组织：

op_host/less_equal_def.cpp：算子定义，声明输入/输出 dtype、format，注册 910B 配置
op_host/less_equal_infershape.cpp：形状推导，输出形状继承输入
op_host/less_equal_tiling.cpp：Tiling 计算，按 dtype 选择模板实例，动态决定启动核数与分块参数
op_kernel/less_equal.h / .cpp：kernel 类与入口
tests/ut/：host tiling UT、kernel UT、精度比对脚本
examples/：aclnn 接口调用示例
Kernel 数据通路
计算核心采用 Compare + Select + Cast 三段式：

Compare(CMPMODE::LE) 对两个输入逐元素比较，生成 bit-packed 掩码（1 bit/元素）
Select 根据掩码从预计算的真值（1.0）和假值（0.0）中选择，输出 half 类型的 1.0/0.0
Cast 将 half 结果转换为 uint8_t 的 1/0，写入 bool 输出
由于 910B 上 Select 仅支持 half/float 输出，无法直接产出 bool，因此需要第三步转换。

关键实现要点
多核切分：按 GetBlockNum() 计算每核处理的数据长度，按 GetBlockIdx() 设置各核 GM 起始地址
输出类型差异：输出队列按 uint8_t（1 字节/元素）分配，与输入的 4/2 字节不同
Tiling 策略：动态获取 AIV 核数并尽量用满，单块大小上限 2048 元素，使核内循环次数最少
常量预计算：真值/假值 tensor 在 Process 开始时一次性填充，避免每次循环重复 Duplicate
