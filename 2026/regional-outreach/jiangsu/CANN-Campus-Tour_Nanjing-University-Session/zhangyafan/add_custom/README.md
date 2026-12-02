# add_custom 算子开发工程

基于 **Ascend C** 编程语言实现的逐元素加法算子，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式为：

```
z = x + y
```

- 算子名称：`add_custom`
- 数据类型：`float16`
- Shape：2 维，形如 `[N2, N1]`（要求 x、y 同形）
- 数据格式：`ND`

## 一、算子功能说明

| 项 | 说明 |
| --- | --- |
| 算子类型 | `AddCustom` |
| 输入 | `x`（float16, ND）、`y`（float16, ND） |
| 输出 | `z = x + y`（float16, ND） |
| Kernel 实现 | 双缓冲（double buffer）流水，按 tile 分块搬运与计算 |
| Tiling 策略 | 多 AI Core 并行 + Core 内分 tile 循环，tiling 参数由 Host 侧下发 |
| 支持硬件 | Ascend 910B 系列 |

## 二、适用环境

-操作系统：Linux（aarch64 / x86_64）
- CANN Toolkit：8.0 及以上版本（含 `find_package(ASC ...)` 算子工程编译模块）
- 硬件：Ascend 910B 系列 AI 处理器
- 依赖工具：CMake >= 3.16、GCC、Python 3（仅验证脚本需要 numpy）

## 三、工程目录结构

```
add_custom/
├── op_host/
│   └── add_custom.cpp        # Host 侧：算子原型注册、Shape 推导、Tiling 实现
├── op_kernel/
│   └── add_custom.cpp        # Kernel 侧：Ascend C 双缓冲加法 kernel
├── scripts/
│   ├── gen_data.py           # 生成输入数据 input_x.bin / input_y.bin / golden_z.bin
│   └── verify_result.py      # 对比算子输出与 numpy 期望结果，输出 PASS/FAIL
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md                 # 本文件
```

## 四、编译命令

在工程根目录执行：

```bash
# 使用默认 CANN 路径 /usr/local/Ascend/ascend-toolkit/latest
./build.sh

# 或显式指定 CANN 软件包路径
./build.sh /usr/local/Ascend/ascend-toolkit/latest
```

编译产物为算子 run 包，输出在 `build/` 目录下（`build/` 与 `build_out/` 为临时产物目录，交付时不应包含）。

## 五、验证方法

1. 生成测试数据（float16，shape `[8, 2048]`）：

```bash
python3 scripts/gen_data.py ./data
```

将生成 `data/input_x.bin`、`data/input_y.bin` 与期望结果 `data/golden_z.bin`。

2. 使用单算子调用工具（如 msOpST，或自行编写的 aclnn 单算子调用程序）加载编译产物中的算子，以 `data/input_x.bin`、`data/input_y.bin` 作为输入执行，得到输出 `output_z.bin`。

3. 校验输出结果：

```bash
python3 scripts/verify_result.py data/input_x.bin data/input_y.bin output_z.bin
```

输出 `PASS: add_custom result matches golden data.` 即验证通过；失败时会打印最大误差及对应下标。

## 六、注意事项

- Host 侧 `TilingFunc` 会保证块间（blockDim）、块内（tileNum）切分均可整除总元素数；极小张量会自动退化为单核处理。
- 若需适配其他芯片型号，请在 `op_host/add_custom.cpp` 中追加 `this->AICore().AddConfig("<型号>")`，并在 CMakeLists.txt 的 kernel 编译处同步调整 `COMPUTE_UNIT` 配置。
- 交付目录中不包含 `.git/`、缓存、编译产物等无关文件；`build/`、`build_out/`、`data/` 均为编译或运行时生成的临时目录。
