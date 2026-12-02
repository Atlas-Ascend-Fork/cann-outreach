# add_custom 算子（Ascend C）

对两个 float16 输入张量 `x`、`y` 执行逐元素加法：`z = x + y`。

- Shape：2 维 `[N2, N1]`，x/y/z 同形状
- 数据类型：float16（half）
- 数据格式：ND
- 目标硬件：AICore（ascend910 / ascend310p）

## 工程结构

```
.
├── add_custom.json            # 算子原型定义（用于 msopgen 生成工程，可选）
├── op_host/
│   ├── add_custom.cpp         # host 侧：算子注册、shape 推导、Tiling 计算
│   └── add_custom_tiling.h    # Tiling 数据结构定义
├── op_kernel/
│   └── add_custom.cpp         # device 侧：Ascend C kernel（双缓冲流水）
├── build.sh                   # 构建脚本（需 CANN Toolkit 环境）
└── README.md
```

## Kernel 实现要点

- 每个核处理 `blockLength = totalLength / 核数` 个元素，核内按 `tileNum * BUFFER_NUM` 分片循环
- 采用 `TPipe` 双缓冲（`BUFFER_NUM = 2`）：CopyIn → Compute（`Add` 指令）→ CopyOut 流水并行
- Host 侧 `TilingFunc` 计算 `totalLength`、`tileNum` 并设置 TilingKey=1 下发

## 编译与部署

在装有 CANN Toolkit 的 Linux 环境中：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh
# 部署生成的算子包
```

若希望用官方脚手架管理，可直接基于 `add_custom.json` 生成：

```bash
msopgen gen -f add_custom.json -i . -c ascend910
```

## 说明

- 本工程在 Windows 环境下创建，无法本地编译；需在装有 CANN Toolkit 的昇腾环境（x86_64/aarch64 Linux）构建验证。
- 若 CANN 版本差异导致头文件（如 `register/tiling_registry.h`）路径不同，可对照官方 samples 仓库 `samples/operator/AddCustom` 微调。
