# add_custom 算子

## 1. 算子功能

`add_custom` 是使用 Ascend C 编程语言实现的逐元素加法自定义算子，对两个输入张量 `x`、`y` 执行逐元素相加，返回结果张量 `z`：

```
z = x + y
```

- 数据类型：`float16`
- Shape：二维 `[N2, N1]`（`x`、`y`、`z` 同形）
- 数据格式：`ND`
- 支持分片（tiling）处理：数据量较大时按 `tileLength` 分片循环执行，尾部分片单独处理

## 2. 工程结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # 算子注册、InferShape、Tiling 实现
│   └── add_custom_tiling.h   # TilingData 定义（Host / Kernel 共用）
├── op_kernel/                # Kernel 侧实现
│   └── add_custom.cpp        # Ascend C Kernel（搬入 -> 计算 -> 搬出）
├── scripts/                  # 辅助与验证脚本
│   ├── gen_data.py           # 生成输入与 golden 数据
│   └── verify_result.py      # 结果精度校验
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（Atlas A2 / Atlas 300I Pro / Atlas 200DK 等，支持 float16） |
| 操作系统 | Linux（aarch64 / x86_64 均可） |
| 软件栈 | CANN Toolkit 开发包（建议 7.0 及以上），已 source `set_env.sh` |
| 依赖 | CMake ≥ 3.5.1、Python 3 + numpy（脚本使用） |

## 4. 编译命令

在 CANN 环境就绪的 Linux 主机上执行：

```bash
# 1. source CANN 环境变量（路径按实际安装位置调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 进入工程目录并执行构建入口
cd add_custom
./build.sh

# 清理构建产物
./build.sh clean
```

构建完成后，Host 侧算子库 `libadd_custom_host.so` 与 Kernel 侧算子库 `libadd_custom_kernel.so` 位于 `build/` 目录下；产物同时安装到 `build/install/lib`。

也可通过 `-DASCEND_CANN_PACKAGE_PATH=<CANN 包路径>` 自定义 CANN 包位置。

## 5. 验证方法

### 5.1 生成测试数据

```bash
cd add_custom/scripts
# 默认生成 shape [2, 16] 的 x、y 输入及 golden 数据 (float16)
python3 gen_data.py
# 或自定义 shape
python3 gen_data.py 8 1024
```

生成文件位于 `scripts/data/`：

- `input_x_{N2}x{N1}.bin`：输入 x
- `input_y_{N2}x{N1}.bin`：输入 y
- `golden_{N2}x{N1}.bin`：期望输出 z = x + y

### 5.2 执行算子

在装有昇腾设备的主机上，使用 CANN 自定义算子标准加载方式（`load_custom_op` 注册 `build/` 下的算子库后，通过 ACL 接口或 TBE/AclNN 调用 `AddCustom` 算子），将生成的 `input_x`、`input_y` 作为算子输入执行，得到实际输出结果文件（如 `result_{N2}x{N1}.bin`，float16 二进制）。

### 5.3 精度校验

```bash
cd add_custom/scripts
python3 verify_result.py data/result_2x16.bin data/golden_2x16.bin
```

输出 `[PASS]` 表示实际输出与 golden 数据一致（相对误差默认阈值 1e-5，可通过第三个参数调整）。
