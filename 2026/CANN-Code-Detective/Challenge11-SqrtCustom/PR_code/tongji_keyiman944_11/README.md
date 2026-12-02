# 同济大学 - Sqrt

- 提交者：keyiman944
- 身份：学生
- 单位：同济大学

## 实现

基于题目初始模板完成 Ascend C Sqrt 算子，支持 float32 / float16、ND 格式、形状 (8, 2048)。

- **op_host**：`MakeSqrtTilingPlan` 按 32B 对齐切分（float32 8 元素 / float16 16 元素），每核下限 2048 元素并按可用核数收敛；`ubFactor = min(blockFactor, (ubSize-1024)/(4*typeSize))`，输入/输出各双缓冲共 4 份 UB，上限 16384。元素数按各维累乘并做溢出检查，0 元素按空张量处理；dtype 仅接受 float32/float16，并据此选择 tilingKey。
- **op_kernel**：通用路径用 `TPipe` + `TQue` 双缓冲，`CopyIn → Compute → CopyOut` 三段式，非 32 字节对齐尾块用 `DataCopyPad`；题目形状命中固定入口时走 8 核 × 2048 元素快路径，一次 `DataCopy` 描述为 8 段相邻 burst，用显式 `MTE2_V` / `V_MTE3` 事件同步，省掉队列初始化开销。
- **计算**：调用原生 `AscendC::Sqrt`（half/float 均由 `vsqrt` 支持），题目约定 x ≥ 0，无需额外定义域处理。

## 验证

WSL2 + CANN 8.5.0，Ascend910B1 CPU 调试模式（tikicpulib / TmSim，8 核）：

- op_host tiling UT：5/5 通过（tilingKey、tiling data、workspace 均与期望一致），覆盖两 dtype 固定形状、1024 元素通用、标量与空张量。
- op_kernel UT：9/9 通过，覆盖两 dtype 固定路径、固定与通用路径逐位一致、1001 元素非对齐尾块、单核多分块、8 核不均分、空张量；每例逐元素与 float64 参考结果比对。
- 精度比对（社区阈值）：float32 MERE=MARE=0，float16 MERE=MARE=0。
- CANNJudge 平台验证通过（PASS），两 case 用时 1.87 μs / 1.94 μs。

本机 x86_64 toolkit 缺少 `/usr/include`（无 root 安装 libc6-dev），ccec 交叉编译的 Opc 预编译阶段报 `stdio.h not found`，用未修改的原始模板同样复现，属本机环境限制；因此未声明本地 NPU 侧编译与实机结果。

## AI 辅助

使用 AI 编程助手协助实现、检查与整理提交。

## 审查修复（2026-11-06）

示例回读输出并逐元素校验；形状推导和测试执行器补齐判空及失败返回；缺失精度数据时返回失败；统一 host UT C++17 和小写 SOC；构建脚本修复含空格路径的清理并支持 --soc；gtest 官方归档开启 TLS 并固定 SHA256。

本次回归：缺失/正确/错误数据、形状空指针和示例校验循环的 C++17 测试通过；Bash 语法和 SOC 参数检查通过。本次未运行完整 CANN SDK UT 或 NPU 实机测试。
