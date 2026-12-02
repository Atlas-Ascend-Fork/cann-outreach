# add_custom 算子

## 1. 算子功能

`add_custom` 使用 Ascend C 编程语言实现，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

数学公式：**z = x + y**

- 输入：`x`、`y`，形状 [N2, N1]（2 维），数据类型 float16，数据格式 ND
- 输出：`z`，形状与输入相同，数据类型 float16，数据格式 ND

## 2. 适用环境

- 硬件：Ascend AI 处理器（Atlas 系列，支持 Ascend C 的型号）
- 软件栈：CANN Toolkit（ascend-toolkit），版本要求与所用 Ascend C 接口匹配
- 操作系统：Linux（aarch64/x86_64 均可，需配套 Ascend 驱动与固件）

## 3. 工程目录结构

```
add_custom/
├── op_host/                  # Host 侧实现与 tiling
│   ├── add_custom.cpp        # 算子注册、shape 推导、tiling 函数
│   └── add_custom_tiling.h   # tiling 数据结构
├── op_kernel/                # Kernel 侧实现
│   ├── add_custom.cpp        # Ascend C kernel（双缓冲流水）
│   └── add_custom_tiling.h   # tiling 数据结构（与 op_host 保持一致）
├── scripts/                  # 辅助与验证脚本
│   ├── gen_data.py           # 生成测试输入 x.bin/y.bin 与期望输出 golden.bin
│   └── verify_result.py      # 对比算子输出 z.bin 与 golden.bin
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md                 # 本文件
```

## 4. 编译命令

在工程根目录执行（需先配置 CANN 环境变量，例如 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`）：

```bash
chmod +x build.sh
./build.sh
```

build.sh 会调用 CMake 配置并编译 Host 侧代码，Kernel 侧代码由 CANN 工具链的 Ascend C 编译流程处理。可通过环境变量 `ASCEND_HOME_PATH` 指定 CANN Toolkit 路径。

## 5. 验证方法

1. 生成测试数据（默认 shape [8, 128]，float16）：

   ```bash
   python3 scripts/gen_data.py
   ```

   生成 `scripts/x.bin`、`scripts/y.bin` 与期望输出 `scripts/golden.bin`。

2. 在 Ascend 环境中运行算子得到输出 `z.bin` 后，对比验证：

   ```bash
   python3 scripts/verify_result.py <z.bin 路径> scripts/golden.bin
   ```

   输出 `PASS` 表示结果在容差（rtol/atol=1e-3）内与 golden 一致；`FAIL` 会打印最大偏差。
