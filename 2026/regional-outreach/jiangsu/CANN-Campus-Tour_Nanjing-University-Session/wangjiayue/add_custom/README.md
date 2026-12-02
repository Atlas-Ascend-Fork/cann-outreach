# add_custom 算子工程

## 1. 算子功能

`add_custom` 是使用 Ascend C 编程语言实现的逐元素加法算子，对两个输入张量 `x`、`y`
执行逐元素相加，返回结果张量 `z`：

```
z = x + y
```

| 项目 | 说明 |
|------|------|
| 算子名称 | `AddCustom`（Kernel 入口函数 `add_custom`） |
| 输入 | `x`、`y`，二维张量，shape 形如 `[N2, N1]` |
| 输出 | `z`，与输入同 shape |
| 数据类型 | `float16`（half） |
| 数据格式 | `ND` |
| 数学公式 | `z = x + y`（逐元素） |

## 2. 实现说明

- **Host 侧（`op_host/`）**：
  - `add_custom.cpp`：算子原型注册（`IMPL_OP`）、shape / dtype 推导、Tiling 计算
    （默认 8 个 AI Core 并行，每核内部分 8 段）。
  - `add_custom_tiling.h`：Tiling 数据结构定义（`totalLength`、`tileNum`）。
- **Kernel 侧（`op_kernel/`）**：
  - `add_custom.cpp`：多核并行 + 核内分段 + `VECIN`/`VECOUT` 双缓冲（`BUFFER_NUM = 2`）
    流水实现，使用 `DataCopy` 搬运、`Add` 向量指令计算。
- **当前 Tiling 约束**：输入元素总数 `N2 * N1` 需能被 `8（核数）× 8（tileNum）× 2（双缓冲）= 128` 整除；
  默认测试 shape `[16, 128]`（共 2048 个元素）满足该约束。

## 3. 适用环境

| 项目 | 要求 |
|------|------|
| 硬件 | Atlas A2 训练系列产品 / Ascend 910B 等 AI Core 设备 |
| 操作系统 | Linux（x86_64 或 aarch64） |
| CANN 软件包 | CANN 8.0 及以上（需包含算子工程 CMake 模块 `ascendc_kernel_cmake`） |
| 依赖工具 | CMake >= 3.16、GCC、Python 3（验证脚本需 numpy） |

## 4. 工程结构

```
add_custom/
├── op_host/                    # Host 侧实现
│   ├── add_custom.cpp          # 算子原型注册、shape推导、tiling 实现
│   └── add_custom_tiling.h     # tiling 数据结构定义
├── op_kernel/                  # Kernel 侧实现
│   └── add_custom.cpp          # Ascend C kernel 实现
├── scripts/                    # 辅助与验证脚本
│   ├── gen_data.py             # 生成输入数据与参考结果
│   └── verify_result.py        # 精度校验
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md                   # 本文件
```

## 5. 编译方法

在工程根目录执行：

```bash
# 默认目标 Ascend910B1
bash build.sh

# 指定 SoC 型号
SOC_VERSION=Ascend310P3 bash build.sh
```

编译成功后会在 `build_out/` 目录下生成算子 `.run` 自安装包。
安装算子包后（运行该 `.run` 包，或 `source` 对应的 `set_env.sh`），
即可通过 aclnn 单算子调用接口 `aclnnAddCustom` 使用本算子。

## 6. 验证方法

1. **生成测试数据**（输入 `x`、`y` 与参考结果 `golden`）：

   ```bash
   cd scripts
   python3 gen_data.py
   ```

2. **执行算子**：在已安装算子包并 `source set_env.sh` 的环境中，通过 aclnn 单算子
   调用方式（或使用配套的执行程序）加载 `input_x.bin`、`input_y.bin` 执行
   `add_custom` 算子，并将输出保存为 `scripts/output.bin`（float16、[16, 128]）。

3. **精度校验**：比对实际输出与参考结果：

   ```bash
   python3 verify_result.py            # 默认比较 scripts/output.bin
   # 或指定输出文件：
   python3 verify_result.py /path/to/output.bin
   ```

   输出 `PASS: 实际输出与参考结果一致`（最大绝对误差满足 float16 容差 `1e-3`）
   即表示验证通过；失败时打印 `FAIL` 并返回非零退出码。
