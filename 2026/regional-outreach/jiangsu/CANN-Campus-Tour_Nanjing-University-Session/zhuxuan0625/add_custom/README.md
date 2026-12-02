# add_custom 算子工程

## 1. 算子功能

`add_custom` 是基于 Ascend C 编程语言实现的自定义算子，对两个输入张量执行逐元素加法：

```
z = x + y
```

- 算子名称：`add_custom`
- 输入：`x`、`y`（2 维张量，Shape 如 `[N2, N1]`）
- 输出：`z`，与输入同 Shape
- 数据类型：`float16`（DT_FLOAT16）
- 数据格式：`ND`

## 2. 工程结构

```
add_custom/
├── build.sh                      # 构建入口脚本
├── CMakeLists.txt                # 顶层构建配置
├── README.md                     # 本说明文档
├── op_host/                      # Host 侧实现
│   ├── CMakeLists.txt
│   └── add_custom.cpp            # 算子注册、shape 推导、DataType 推导、tiling 函数
├── op_kernel/                    # Kernel 侧实现
│   ├── CMakeLists.txt
│   ├── add_custom.cpp            # Ascend C 核函数实现（多核 + 双缓冲流水）
│   └── add_custom_tiling.h       # Tiling 结构体定义
└── scripts/                      # 辅助脚本与测试脚本
    ├── gen_data.py               # 生成输入数据 x.bin / y.bin
    └── verify_result.py          # 对比输出 z.bin 与 numpy 参考结果
```

## 3. 适用环境

- 硬件：昇腾 AI 处理器（默认目标 `ascend910b`，同时支持 `ascend310p`）
- 软件：CANN Toolkit 8.0 及以上版本（需支持 `find_package(ASC)` 及 `npu_op_*` CMake 宏）
- 操作系统：Linux（aarch64 或 x86_64）
- Python 3.x + numpy（仅测试脚本需要）

## 4. 编译方法

在工程根目录执行：

```bash
bash build.sh
# 指定芯片版本与 CANN 安装路径：
bash build.sh -v ascend910b -i /usr/local/Ascend/ascend-toolkit/latest
```

构建产物（算子运行包 `custom_opp_*.run` 等）输出到 `build/` 目录。

也可手动分步执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -B build -DASCEND_COMPUTE_UNIT=ascend910b -Dvendor_name=add_custom
cmake --build build -j
```

## 5. 验证方法

测试与验证脚本统一放在 `scripts/` 目录：

1. 生成输入数据（默认 Shape [8, 16]，可通过参数指定）：

   ```bash
   python3 scripts/gen_data.py --shape 8 16 --dir ./data
   ```

   该脚本会生成 `data/x.bin`、`data/y.bin`（float16），以及 numpy 计算的参考结果 `data/golden.bin`。

2. 通过 ACL/单算子方式在昇腾环境加载并执行算子，得到输出 `data/z.bin`
   （可使用 CANN 自带的算子执行工具或 ACL 单算子调用样例，将输出保存为 `z.bin`）。

3. 校验结果：

   ```bash
   python3 scripts/verify_result.py --golden ./data/golden.bin --result ./data/z.bin
   ```

   脚本以 float16 精度容差对比输出与参考结果，全部一致则打印 `PASS`。

## 6. 实现要点

- **Host 侧**：`TilingFunc` 计算元素总数 `totalLength` 写入 TilingData，`SetBlockDim(8)` 使用 8 个 AI Core 并行；Shape/DataType 推导保证 `z` 与输入一致。
- **Kernel 侧**：采用多核切分 + 核内双缓冲（`BUFFER_NUM=2`）流水；按 `TILE_LENGTH=4096` 分片搬运，自动处理块尾/片尾余数。
