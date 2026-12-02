# InplaceRsqrt 自定义算子（AscendC）

## 1. 算子功能

`InplaceRsqrt` 是一个原位（in-place）逐元素计算算子，对输入张量 `self` 的每个元素计算
`1/sqrt(x)`，并把结果**直接写回 self 的同一块 GM 内存**，即：

```
self = 1 / sqrt(self)
```

- Shape：4 维 `[N4, N3, N2, N1]`
- 数据类型：`float16`（half）
- 数据格式：`ND`
- Kernel 侧输入参数：`LocalTensor` 对应的 GM 指针 `self`（`T = half`）

实现要点：

- 使用 AscendC 向量指令 `Rsqrt`（底层对应 `vrsqrt` 等效向量指令）对整块数据进行批量向量化计算，无标量循环；
- 多核（AI Vector 核）并行 + 双缓冲（`BUFFER_NUM = 2`）流水线；
- 读入与写回均使用 `DataCopyPad`，支持任意元素数（含尾块），不需要形状对齐；
- Host 侧 Tiling 按 Vector 核数均分数据，通过 `InplaceRsqrtTilingData`（`totalLength`、`tileNum`）下发到 Kernel。

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | Atlas A2 / Ascend 910B 系列（默认 `ascend910b`，可通过环境变量换成其他系列） |
| CANN 软件包 | 8.0 及以上（提供 `npu_op_*` CMake modules 与 `find_package(ASC)`） |
| 操作系统 | Linux（构建与运行） |
| Python | 3.x，且装有 numpy（仅验证脚本需要） |

## 3. 工程目录

```
InplaceRsqrt
├── CMakeLists.txt              # 顶层构建配置
├── build.sh                    # 构建入口
├── op_host
│   ├── inplace_rsqrt.cpp       # 算子原型注册、Shape 推导、Tiling 实现
│   └── inplace_rsqrt_tiling.h  # Host/Kernel 共享的 Tiling 数据结构
├── op_kernel
│   └── inplace_rsqrt.cpp       # Kernel 侧实现（Rsqrt 向量化 + 原位写回）
└── scripts
    ├── gen_data.py             # 生成输入与 golden 数据
    └── verify_result.py        # 校验算子输出与 golden 是否一致
```

## 4. 编译

在工程根目录执行：

```bash
bash build.sh
```

指定其他芯片系列时：

```bash
ASCEND_SOC_SERIES=ascend910b6 bash build.sh
```

等价的 CMake 命令：

```bash
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b -Dvendor_name=customize
cmake --build build --target binary package --parallel 8
```

编译成功后，产物在 `build/` 目录下，包含 `.run` 格式的算子安装包（内含
aclnn 单算子调用库、Tiling 库与 Kernel 库）。在 NPU 环境安装算子包：

```bash
./build/*.run
```

## 5. 验证方法

1. **生成数据**（产生 `data/input.bin` 与 `data/golden.bin`）：

   ```bash
   python3 scripts/gen_data.py --shape 64,32,16,16 --outdir ./data
   ```

2. **执行算子**：安装算子包后，通过 aclnn 接口调用 `InplaceRsqrt`（输入即输出，
   同一块设备内存），执行后将 `self` 张量 dump 为 float16 保存为
   `data/output.bin`。

3. **校验结果**：

   ```bash
   python3 scripts/verify_result.py --golden ./data/golden.bin --output ./data/output.bin
   ```

   输出 `[PASS]` 表示所有元素在容差（默认 `rtol=1e-2, atol=1e-3`）内一致；
   输出 `[FAIL]` 时会给出首个超差元素的下标与数值。

## 6. 注意事项

- 输入元素必须为正数，否则结果为 `Inf`/`NaN`；
- 算子为原位语义，调用后原输入张量内容被覆盖；
- `tileNum` 固定为 8192 个元素（16KB UB buffer），如需调整请同步修改
  `op_host/inplace_rsqrt.cpp` 中的 `TilingFunc`。
