# add_custom 算子工程

基于 **Ascend C** 编程语言实现的自定义算子 **AddCustom**，对两个输入张量 `x`、`y` 执行逐元素加法，输出结果张量 `z`。

## 1. 算子功能

- **数学公式**：`z = x + y`（逐元素加法）
- **算子名称**：`add_custom`
- **输入/输出**：

| 名称 | 角色 | 数据类型 | 数据格式 | Shape |
| ---- | ---- | -------- | -------- | ----- |
| x    | 输入 | float16  | ND       | [N2, N1] |
| y    | 输入 | float16  | ND       | [N2, N1] |
| z    | 输出 | float16  | ND       | [N2, N1]（与 x 同形） |

- **实现说明**：
  - Host 侧（`op_host/add_custom.cpp`）：完成算子注册、Shape/DataType 推导，以及 Tiling——按平台 Vector 核数（`GetCoreNumAiv`）确定并行 `blockDim`，并计算 16 元素（32B）对齐的分片长度 `tileLength` 写入 tiling data。
  - Kernel 侧（`op_kernel/add_custom.cpp`）：多 AI Core 并行，每核处理一段连续数据；MTE2 搬入 → 向量 `Add` → MTE3 搬出，队列深度 2 实现双缓冲；尾块按 32B 对齐处理。
  - 输出与输入 shape 不一致、或 x/y shape 不一致时返回失败。

## 2. 目录结构

```
add_custom/
├── CMakeLists.txt              # 构建配置
├── build.sh                    # 构建入口
├── README.md                   # 本文件
├── op_host/
│   └── add_custom.cpp          # Host 侧：算子注册 + Tiling 实现
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧：Ascend C kernel 实现
└── scripts/
    ├── gen_data.py             # 生成测试数据（x/y/golden_z）
    ├── verify_result.py        # 校验实际输出 z 与 x + y 是否一致
    └── check_project.sh        # 工程文件完整性检查
```

## 3. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 操作系统 | Linux x86_64 / aarch64 |
| CANN 版本 | 8.0.RC1 及以上（依赖 `PlatformAscendC::GetCoreNumAiv` 等 gert 接口） |
| 硬件 | Atlas A2（Ascend910B 系列）等支持 Ascend C 的 AI 处理器，已适配 ascend910 / ascend310p / ascend910b |
| Python | Python 3.7+（仅验证脚本需要，依赖 numpy） |

## 4. 编译方法

在 Linux 环境下（已安装 CANN Toolkit）：

```bash
# 默认目标 Ascend910B1
bash build.sh

# 或指定芯片型号
bash build.sh ascend910
```

也可通过环境变量指定 CANN 安装路径：

```bash
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
bash build.sh
```

编译产物位于 `build/` 目录（`libcust_optiling.so` 等）。`build/` 属于编译产物，交付打包前请先删除。

## 5. 验证方法

### 5.1 工程完整性检查

```bash
bash scripts/check_project.sh
```

### 5.2 生成测试数据

```bash
# 生成 shape [8, 2048] 的 x/y 及期望输出 golden_z
python3 scripts/gen_data.py --n2 8 --n1 2048 --out_dir ./output
```

### 5.3 运行算子并校验

在 NPU 环境（或 CPU 仿真环境）中运行算子后，将实际输出保存为 `output/z.npy`（float16，shape 与输入相同），然后执行：

```bash
python3 scripts/verify_result.py --data_dir ./output --atol 1e-3
```

输出 `PASS: z == x + y` 即验证通过；否则退出码为 1。

### 5.4 二次开发建议

若需基于本工程做 ACL 调用级验证，可在 NPU 环境安装算子包（将编译产物部署到 `ASCEND_CUSTOM_OPP_PATH` 指向的目录），再通过 ACL 接口加载并执行 `add_custom`，最后用 `scripts/verify_result.py` 校验。

## 6. 注意事项

- 本工程按 **2 维 shape [N2, N1]** 约定设计，Shape 推导与 Tiling 对任意维度的同形张量同样成立，可直接扩展使用。
- float16 精度有限，校验容差默认 `atol = 1e-3`。
- 请勿在交付目录中执行 `git init`，也不要混入 `.git/`、编译产物、日志、压缩包等无关文件。
