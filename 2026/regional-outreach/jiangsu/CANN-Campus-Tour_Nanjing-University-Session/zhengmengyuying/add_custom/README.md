# add_custom 算子

基于 Ascend C 编程语言实现的逐元素加法算子，数学公式为：

```
z = x + y
```

其中 `x`、`y`、`z` 均为张量，Shape 为 2 维（如 `[N2, N1]`），数据类型为 `float16`，数据格式为 `ND`。

## 目录结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # 算子注册与 tiling 实现
│   └── add_custom_tiling.h   # tiling 数据结构定义
├── op_kernel/                # Kernel 侧实现
│   └── add_custom.cpp        # AI Core 上的 Add 计算实现
├── scripts/                  # 辅助与验证脚本
│   ├── gen_data.py           # 生成测试输入与 golden 数据
│   ├── verify_result.py      # 输出与 golden 比对
│   └── run_test.sh           # 测试入口脚本
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

## 适用环境

- 操作系统：Linux（Ubuntu 18.04/20.04/22.04 或 openEuler）
- 昇腾 AI 处理器（如 Atlas A2 / Atlas 300I 系列等支持 Ascend C 的型号）
- CANN Toolkit 8.0 及以上版本（Ascend C 编程模型）
- Python 3.7+（用于脚本生成与校验数据）

## 算子功能

对两个同形状的 `float16` 张量 `x`、`y` 执行逐元素相加，输出结果张量 `z`：

- 输入：`x`（float16, ND）、`y`（float16, ND），Shape 为 2 维 `[N2, N1]`
- 输出：`z`（float16, ND），与输入同形状
- Kernel 侧采用双缓冲（`BUFFER_NUM = 2`）流水并行，数据按块循环搬入 UB 计算后写回 Global Memory。

## 编译命令

在安装了 CANN Toolkit 的昇腾环境（或交叉编译环境）中执行：

```bash
bash build.sh
# 或指定 toolkit 路径
bash build.sh /usr/local/Ascend/ascend-toolkit/latest
```

构建产物输出到 `build/` 目录。

## 验证方法

测试脚本统一位于 `scripts/`：

1. 生成测试数据与 golden 结果：

   ```bash
   python3 scripts/gen_data.py 8 128 ./data
   ```

2. 在昇腾执行环境中运行算子（ace / msCyphers 等方式），生成输出文件 `data/z.bin`。

3. 比对算子输出与 golden 结果：

   ```bash
   python3 scripts/verify_result.py data/z.bin data/golden_z.bin 1024
   ```

   输出 `[verify] PASS: result matches golden` 即表示结果正确。

也可直接运行测试入口脚本（自动生成数据，若有算子输出则自动校验）：

```bash
bash scripts/run_test.sh 8 128
```
