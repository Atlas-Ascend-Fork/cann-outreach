# 添加你的团队信息

## 团队信息

- 提交者: sshnuke (sshnuke@qq.com)
- 身份: 个人开发者
- 单位: 个人

## 成员

- sshnuke: 提交者, sshnuke@qq.com

## 实现思路

### op_host（AddcmulTilingFunc）

- 平台信息：经 GetPlatformInfo 取 AIV 核数与 UB 大小；GetWorkspaceSize 下发 workspace，纯 Vector 计算无额外 workspace。
- 属性链路：`GetAttrs()->GetAttrPointer<float>(0)` 读取 value（缺省按 1.0 处理）写入 `tiling->value`；`reserved` 显式清零，保证 TilingData 序列化结果确定。
- tilingKey：输入 dtype 为 float16 时选择 `ADDCMUL_TPL_SCH_MODE_0`（half 实例），否则选择 `ADDCMUL_TPL_SCH_MODE_1`（float 实例）。
- 切分策略：totalNum 为三路输入元素总数（三输入同形状）；按每核至少 1024 个元素估算所需核数后均分得到 blockFactor；ubFactor 按 UB 预算（4 条双缓冲队列 + 2 块临时 Tensor、预留一半 UB）与 MAX_TILE=4096 取小；SetBlockDim 为实际启动核数。

### op_kernel（NsAddcmul::Addcmul）

- 三输入队列：input/x1/x2 各一条 `TQue<VECIN, 2>` 双缓冲队列，CopyIn 中各自 AllocTensor/DataCopy/EnQue，三路 GM 偏移按 `GetBlockIdx() * blockFactor` 同步推进，尾核按剩余元素数截断。
- 复合计算：`Mul(x1, x2)` → `Duplicate(value)` → `Mul(prod, value)` → `Add(input, prod)`，两块 `TBuf<VECCALC>` 临时 Tensor（prodBuf 复用两次乘法结果）。
- 对齐处理：GM 搬运地址与长度均 32B 对齐时走 DataCopy，非对齐尾块退回 DataCopyPad，保证任意 blockFactor 下的搬运正确性。
- 双缓冲：所有队列 BUFFER_NUM=2，CopyIn/Compute/CopyOut 三段流水并行。
