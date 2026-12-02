# Addcmul 算子

## 案例说明

Addcmul 为"加法 + 乘法"组合算子：`y = input + value * x1 * x2`，在优化器参数更新、权重衰减等场景大量使用。

| 项目 | 说明 |
| :--- | :--- |
| 输入 | input、x1、x2：float32/float16 张量，ND 格式，形状 (8, 2048) |
| 属性 | value：float，乘积缩放系数 |
| 输出 | y：与输入同 dtype、同形状 |

## 实现过程

### op_host

AddcmulTilingFunc 读取平台信息（AIV 核数、UB 大小）与属性 value，按输入 dtype 通过 GET_TPL_TILING_KEY 选择 half/float 模板实例；totalNum 取三路输入 shape 逐维相乘，多核均分得到 blockFactor，ubFactor 按 UB 预算与 MAX_TILE=4096 取小，最终 SetBlockDim 设置启动核数。TilingData 增加 reserved 显式补齐字段，保证 UT 序列化比对确定。

### op_kernel

核函数按 tilingKey 实例化为 half/float 两个版本。Addcmul 类持有三条 VECIN 队列与一条 VECOUT 队列（BUFFER_NUM=2 双缓冲）及两块 VECCALC 临时 Tensor。CopyIn 中三路输入各自 AllocTensor/DataCopy/EnQue；Compute 中 `Mul(x1,x2)` → `Duplicate(value)` → `Mul(×value)` → `Add(+input)` 完成复合计算；CopyOut 回写 GM。GM 偏移按 `GetBlockIdx() * blockFactor` 切分，32B 对齐走 DataCopy、非对齐尾块走 DataCopyPad。

## 运行样例

- UT：执行 `bash build.sh`（op_host tiling UT + samples 数据生成 + op_kernel UT + 精度比对）
- aclnn 调用示例：见 examples/
