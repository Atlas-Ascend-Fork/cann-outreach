# 梧桐森智能科技（东莞）有限公司

## 团队信息

- 提交者：sws168（AtomGit：gcw_pyX6elFL）
- 身份：企业员工
- 单位：梧桐森智能科技（东莞）有限公司
- 邮箱：w980739@qq.com

## Addcmul

计算 `y = input + value * x1 * x2`。三个输入和输出使用相同形状及数据类型，支持 ND float32 / float16。

Host 校验三路输入的形状和类型，按 32 字节对齐切分多核任务，根据 UB 容量分块，并通过 TilingData 传递 `value`。Kernel 使用三路输入队列及输出队列，以 `Duplicate → Mul → Mul → Add` 完成计算；float16 先转 float32，写回时使用就近偶数舍入。非对齐尾部使用 DataCopyPad。

## 验证记录

[CANNJudge 提交 1399926](https://cannjudge.cn/cann_code_detective/challenge14-addcmul/addcmul/submission/6afd851785ad43bbe00a340f) 于 2026-11-18 通过 2/2 测试点，两项输出错误占比均为 0.00%，用时分别为 6.12 μs、11.32 μs。

四项生产源码与平台下载的通过版本一致。`tests/ut` 下同步了两项夹具：初始化新增的 `value`，限制单次 UB 数据量，并按类型检查 TilingData 字段。本机未安装 CANN SDK，未执行本地编译或 CPU Kernel UT；平台的只读测试目录也未包含这两项夹具调整。
