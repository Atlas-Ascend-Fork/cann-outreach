# Relu 算子（AscendC 自定义算子）

## 1. 算子功能

使用 AscendC 框架开发的 ReLU 激活算子，对输入逐元素执行：

```
y = max(x, 0)
```

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | `Relu` |
| 输入 | `x`（1 个） |
| 输出 | `y`（1 个），Shape 与输入一致 |
| Shape | 4 维，如 `[N4, N3, N2, N1]` |
| 数据类型 | float16 |
| 数据格式 | ND |

实现要点：
- **Host 侧**（`op_host/`）：注册算子输入输出定义、Shape 推导（输出 Shape 等于输入 Shape）、tiling 计算（把元素总数写入 `ReluTilingData`）。
- **Kernel 侧**（`op_kernel/`）：以 `TILE_LENGTH = 4096` 分片、double buffer（`BUFFER_NUM = 2`）流水搬运，使用向量指令 `Maxs(y, x, 0)` 完成计算，末片自动处理余数。

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | 昇腾 AI 处理器（如 Atlas 800/300I/300T 等，按 SoC 型号编译） |
| CANN Toolkit | 8.0.RC1 及以上（需包含 `ascendc_library` CMake 接口与 bishe/shader 编译链） |
| 操作系统 | Linux（EulerOS / Ubuntu 等，aarch64 或 x86_64） |
| 依赖软件 | CMake >= 3.16、GCC（C++14）、Python 3.x、numpy（仅验证脚本需要） |
| 环境变量 | `ASCEND_HOME_PATH` 指向 CANN Toolkit 安装目录，如 `/usr/local/Ascend/ascend-toolkit/latest` |

## 3. 目录结构

```
relu_op/
├── op_host/              # Host 侧实现
│   ├── relu.cpp          # 算子注册、Shape 推导、tiling
│   └── relu_tiling.h     # Host/Kernel 共用 tiling 结构
├── op_kernel/            # Kernel 侧实现
│   └── relu.cpp          # ReLU Kernel（Maxs 实现）
├── scripts/              # 辅助与验证脚本
│   ├── gen_data.py       # 生成 float16 随机输入 input.bin
│   └── verify_result.py  # 对比算子输出与 golden
├── build.sh              # 构建入口
├── CMakeLists.txt        # 构建配置
└── README.md
```

## 4. 编译命令

```bash
# 设置 CANN 环境变量（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

cd relu_op
./build.sh Ascend910B1     # SoC 型号按实际硬件选择：Ascend310P3 / Ascend910B1 等
```

构建产物输出到 `out/` 目录（Host 侧 `librelu_custom.so` 与 Kernel 侧算子文件）。

## 5. 验证方法

### 5.1 生成测试数据

```bash
cd scripts
python3 gen_data.py 4,8,16,32 ./data
# 生成 ./data/input.bin（4 维 [4,8,16,32]，float16，含正负值）
```

### 5.2 执行算子并验证

将 `out/` 与 `scripts/data` 部署到目标环境后运行算子（标准自定义算子推理流程），得到输出 `output.bin`，然后：

```bash
python3 verify_result.py ./data/input.bin ./data/output.bin
# 输出 "验证通过" 即表示算子输出与 golden (max(x,0)) 一致
```

`verify_result.py` 会逐元素比较算子输出与 `np.maximum(x, 0)`，容差为 `1e-3`（float16 精度），并打印前 10 个不一致元素的具体数值便于定位问题。

### 5.3 验证要点

- 正负值混合输入：确认负数被截断为 0、正数保持不变。
- 边界值：确认 `0`、`+inf`、`-inf`、`nan` 输入行为符合预期（0 → 0，-inf → 0）。
- 非 4096 倍数规模：如 `1,1,1,4097`，确认末片余数处理正确。
