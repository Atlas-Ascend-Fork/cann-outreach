# add_custom 算子

## 1. 算子功能

`add_custom` 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式为：

```
z = x + y
```

- **Shape**：2 维，如 `[N2, N1]`，且 `x`、`y`、`z` 三者 shape 一致
- **数据类型**：float16（half）
- **数据格式**：ND
- **输入**：`x`（REQUIRED，DT_FLOAT16，ND）、`y`（REQUIRED，DT_FLOAT16，ND）
- **输出**：`z`（REQUIRED，DT_FLOAT16，ND）

实现说明：Kernel 侧基于 Ascend C 编写，采用双缓冲（`BUFFER_NUM=2`）的 CopyIn→Compute→CopyOut 流水；Host 侧按输入 shape 计算 `totalLength`，默认使用 8 个 AI Core、每核内部分 8 片循环处理。

## 2. 适用环境

- 硬件：昇腾（Ascend）AI处理器，如 Atlas 300/200 系列等支持 Ascend C 的设备
- 软件：CANN Toolkit（含 `ccec` 编译器、`kernel_tiling`、`exe_graph` 等头文件与库），通过环境变量 `ASCEND_CANN_PACKAGE_PATH` 指定安装路径，默认 `/usr/local/Ascend/ascend-toolkit/latest`
- 操作系统：Linux（EulerOS / Ubuntu 等）
- 依赖：CMake ≥ 3.16、GCC（C++14）、Python 3（仅验证脚本需要，且需 numpy）

## 3. 工程目录结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # 算子注册、shape 推导、tiling
│   └── add_custom_tiling.h   # tiling 数据结构
├── op_kernel/                # Kernel 侧实现
│   └── add_custom.cpp        # Ascend C kernel（双缓冲流水实现）
├── scripts/                  # 辅助与验证脚本
│   ├── gen_data.py           # 生成输入/期望输出二进制数据
│   └── verify_result.py      # 结果精度校验
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

## 4. 编译命令

```bash
# 使用默认 CANN 路径
bash build.sh

# 或显式指定 CANN 安装路径
ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest bash build.sh
```

构建产物输出到 `build_out/` 目录（Host 侧动态库 `add_custom_host` 与 Kernel 对象等）。

## 5. 验证方法

测试/验证脚本统一位于 `scripts/`：

1. **生成数据**

   ```bash
   python3 scripts/gen_data.py
   ```

   在 `scripts/` 下生成 `x.bin`、`y.bin`（随机输入）和 `golden.bin`（期望输出 `x + y`）。

2. **执行算子**（需将工程部署/编译到对应算子库后，按 CANN 自定义算子调用方式在 APU/NPU 上运行，得到 `z_out.bin`）。

3. **校验结果**

   ```bash
   python3 scripts/verify_result.py [z_out.bin 路径] [golden.bin 路径]
   # 不带参数时默认校验 scripts/z_out.bin 与 scripts/golden.bin
   ```

   输出 `PASS` 表示 `z` 与 golden 逐元素最大误差小于 1e-5，校验通过；否则输出 `FAILED` 并返回非零退出码。
