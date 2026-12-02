# Relu 算子（AscendC）

基于 AscendC 框架开发的 Relu 算子：`y = max(x, 0)`。

## 算子规格

| 项目 | 规格 |
| --- | --- |
| 算子名称 | Relu |
| 输入 / 输出 | 1 输入（x）、1 输出（y） |
| Shape | 4 维 `[N4, N3, N2, N1]`，输出与输入一致 |
| 数据类型 | float16 |
| 数据格式 | ND |

## 目录结构

```
relu/
├── op_host/
│   ├── relu.cpp          # Host 侧：Shape 推导、数据类型推导、Tiling 与注册
│   └── relu_tiling.h     # Host/Kernel 共用的 Tiling 数据结构
├── op_kernel/
│   └── relu_kernel.cpp   # Kernel 侧：AscendC 实现（Max(x, 0)）
└── Relu.json             # msopgen 算子定义文件
```

## 实现要点

- **ND 处理**：4 维张量在 ND 格式下按一维元素序列处理，`totalNum` 为各维乘积。
- **两级并行**：数据按 AI Core 数量切分为连续 block，block 内部再按 `tileLength`（1024 元素）分片，双缓冲（`BUFFER_NUM = 2`）流水执行 CopyIn → Compute → CopyOut。
- **ReLU 计算**：通过 `Max(x, 0)` 实现；0 张量在 Init 阶段用 `Duplicate` 生成。
- **尾块处理**：fp16 下单个 repeat 处理 128 个元素，不能整除的尾部通过位掩码（mask）只计算有效元素，避免越界。

## 构建与部署

1. 使用 msopgen 生成算子工程（以昇腾 910B 为例）：

   ```bash
   msopgen gen -i Relu.json -f ascend910b1 -c ai_core-Ascend910B1 -out ./msoprelu
   ```

2. 将本目录下的 `op_host/`、`op_kernel/` 源码合并进生成的工程（或直接以本目录为工程主体，按目标 CANN 版本的 CMake 模板补齐构建脚本）。

3. 编译与部署：

   ```bash
   ./build.sh                 # 编译生成自定义算子包
   cd build_out && ./custom_opp_*.run   # 安装算子包
   ```

## 说明

- `totalNum` 使用 `uint32_t` 累乘，要求 4 维各维乘积不超过 4G-1，常规 4D shape 均满足。
- Tiling 回调中使用的 `GetRawTilingDataPointer` / `GetRawTilingDataSize` 等接口在不同 CANN 版本间略有差异，若编译报错请对照目标版本的头文件（`tiling/tiling_context.h`）微调。
