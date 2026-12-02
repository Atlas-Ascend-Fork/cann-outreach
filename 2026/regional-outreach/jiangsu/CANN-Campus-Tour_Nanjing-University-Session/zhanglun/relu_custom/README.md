# Relu 算子工程（AscendC）

## 一、算子功能

`Relu` 算子实现修正线性单元（Rectified Linear Unit）激活函数：

```
y = max(x, 0)
```

- 输入：1 个，`x`，shape 为 4 维（如 `[N4, N3, N2, N1]`），数据类型 `float16`，数据格式 `ND`
- 输出：1 个，`y`，shape、数据类型、数据格式与输入一致
- 实现方式：AscendC 框架，Kernel 侧使用向量化指令 `Maxs` 完成逐元素计算，Host 侧完成 shape 推导、数据类型推导与 tiling 切分

## 二、适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器（Ascend 910 / 910B 系列） |
| CANN Toolkit | 7.0 及以上版本（AscendC 框架） |
| 操作系统 | Linux（Ubuntu 18.04/20.04/22.04、Kylin V10 等） |
| Python | 3.7+（仅验证脚本需要，依赖 numpy） |

使用前请确保已安装 CANN Toolkit 并完成环境初始化：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 三、目录结构

```
relu_custom/
├── op_host/                  # Host 侧实现
│   ├── relu.cpp              # 算子注册、shape 推导、数据类型推导、tiling
│   └── relu_tiling.h         # Host/Kernel 共享的 tiling 数据结构
├── op_kernel/                # Kernel 侧实现
│   └── relu.cpp              # KernelRelu 类，double-buffer流水，Maxs 计算
├── scripts/                  # 辅助与验证脚本
│   ├── gen_data.py           # 生成输入数据 input_x.bin 与期望输出 golden_y.bin
│   └── verify_result.py      # 比对算子输出与期望结果
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md                 # 本文件
```

## 四、编译方法

```bash
cd relu_custom
./build.sh
```

或手动执行：

```bash
mkdir -p build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

编译依赖 CANN Toolkit 提供的 `bisheng` 编译器，产物位于 `build/` 目录（`relu_kernel.o` 与 `librelu_host.so`）。

## 五、验证方法

本工程提供基于二进制数据的快速数值验证：

1. 生成测试数据（输入与 golden 期望输出，均为 float16）：

   ```bash
   python3 scripts/gen_data.py 4096
   ```

   默认生成 `scripts/input_x.bin` 与 `scripts/golden_y.bin`。

2. 在昇腾环境上运行算子后，将输出保存为 `output_y.bin`，与期望结果比对：

   ```bash
   python3 scripts/verify_result.py output_y.bin scripts/golden_y.bin
   ```

   全部元素在 `rtol=1e-3, atol=1e-3` 容差内一致时输出 `[PASS]`，否则输出 `[FAIL]` 及最大误差位置。

3. 若需接入 `msopst` 进行端到端 ST 测试，可按官方模板基于本工程的算子原型（输入 `x`：`float16`/`ND` 4 维）编写用例文件后执行。

## 六、说明

- tiling 策略：按总元素数均分至各 AI Core，单次循环长度不超过 16384 个元素，Kernel 侧采用双缓冲（`BUFFER_NUM=2`）流水。
- 本工程仅包含源代码与脚本，不含编译产物、缓存、日志及任何版本管理元数据。
