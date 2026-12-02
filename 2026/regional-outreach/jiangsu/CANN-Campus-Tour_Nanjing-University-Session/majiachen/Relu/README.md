# Relu 算子

基于 **AscendC** 框架开发的 Relu（Rectified Linear Unit）自定义算子，适用于华为昇腾（Ascend）AI 处理器。

## 一、算子功能

计算逐元素修正线性单元：

```
y = max(x, 0)
```

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | `Relu` |
| 输入 | 1 个：`x`，float16 |
| 输出 | 1 个：`y`，float16，与输入同形状 |
| Shape | 4 维，形如 `[N4, N3, N2, N1]`，任意合法维度取值 |
| 数据格式 | ND |
| 数据类型 | float16 |

实现要点：
- **Host 侧**（`op_host/relu.cpp`）完成输入输出注册、4 维形状解析与 tiling 切分（按核数与 tile 对齐切分数据，写入 `ReluTilingData`）。
- **Kernel 侧**（`op_kernel/relu.cpp`）在 AI Core 上以双缓冲流水执行：`DataCopy` 搬入 → `Max(y, x, 0)`（利用 `Duplicate` 生成的零张量）→ `DataCopy` 搬出，即 `relu(x) = max(x, 0)`。

## 二、适用环境

- 昇腾 AI 处理器：Ascend 910 / 910B / 310P
- 操作系统：Linux（aarch64 / x86_64）
- CANN Toolkit：推荐 6.3 及以上版本（含 `op_def_registry`、`platform_ascendc` 等 AscendC 接口）
- 依赖：Python 3.7+、numpy（仅验证脚本使用）

## 三、目录结构

```
Relu/
├── op_host/
│   ├── relu.cpp          # Host 侧：算子注册 + tiling 实现
│   └── relu_tiling.h     # tiling 数据结构定义
├── op_kernel/
│   └── relu.cpp          # Kernel 侧：AscendC 设备代码
├── scripts/
│   ├── gen_data.py       # 生成测试输入数据
│   ├── verify_result.py  # 输出精度校验
│   └── run_test.sh       # 端到端验证脚本
├── build.sh              # 构建入口
├── CMakeLists.txt        # 构建配置
└── README.md
```

## 四、编译命令

在工程根目录执行：

```bash
bash build.sh
# 或显式指定 CANN Toolkit 路径
bash build.sh /usr/local/Ascend/ascend-toolkit/latest
```

编译产物位于 `build/`，算子运行包（run 包）输出到 `output/`。执行 run 包完成算子安装：

```bash
bash output/*.run
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 五、验证方法

1. 生成测试数据（4 维 fp16，含正负值以覆盖两个分支）：

   ```bash
   python3 scripts/gen_data.py --n4 2 --n3 4 --n2 8 --n1 16 --out scripts/data/input.bin
   ```

2. 在昇腾环境执行算子，将输入 `scripts/data/input.bin` 送入 Relu 算子，输出写入 `scripts/data/output.bin`（可使用 CANN 的 ACL 单算子推理接口或 `atc` + `msModelSlim` 流程）。

3. 校验结果：

   ```bash
   python3 scripts/verify_result.py \
       --output scripts/data/output.bin \
       --expected scripts/data/input_expected.npy
   ```

   输出 `[PASS]` 表示所有元素与 `numpy.maximum(x, 0)` 一致（默认 rtol/atol = 1e-3）。

也可直接运行一体化脚本：`bash scripts/run_test.sh`。
