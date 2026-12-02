# add_custom 算子

## 算子功能

`add_custom` 是一个基于 Ascend C 编程语言实现的自定义逐元素加法算子，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式为：

```
z = x + y
```

- **Shape**：2 维，如 `[N2, N1]`（`x`、`y`、`z` 形状相同）
- **数据类型**：float16（half）
- **数据格式**：ND
- **输入**：`x`（float16，ND）、`y`（float16，ND）
- **输出**：`z`（float16，ND）

## 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | Atlas 系列昇腾 AI 处理器（如 Atlas 200/500 A2、Atlas 800 等支持 Ascend C 的产品） |
| 操作系统 | Linux（Ubuntu 20.04/22.04 等） |
| CANN 版本 | CANN 8.0 及以上（含 Ascend C 编译工具链） |
| 依赖 | Python 3.7+、numpy（用于数据生成与验证）、GCC 7.3+ |

## 工程结构

```
add_custom/
├── op_host/               # Host 侧实现
│   ├── add_custom.cpp     #   算子注册、shape 推导、tiling 计算
│   └── add_custom_tiling.h#   tiling 数据结构定义
├── op_kernel/             # Kernel 侧实现
│   └── add_custom.cpp     #   Ascend C device 侧 kernel 实现
├── scripts/               # 辅助脚本
│   ├── gen_data.py        #   生成测试输入数据 x.bin / y.bin
│   ├── verify_result.py   #   校验输出 z.bin 与期望结果
│   └── run_test.py        #   端到端测试入口
├── build.sh               # 构建入口
├── CMakeLists.txt         # 构建配置
└── README.md              # 说明文档
```

## 编译命令

在已安装 CANN 工具包的昇腾环境下，于工程根目录执行：

```bash
# 若 CANN 未安装在默认路径，先设置环境变量
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest

# 构建算子
./build.sh
```

或使用 CMake 直接构建：

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

编译成功后生成算子 kernel 产物与 Host 侧算子库。

## 验证方法

测试脚本统一位于 `scripts/` 目录：

1. **生成测试数据**（随机生成 `[N2, N1]` float16 输入）：

   ```bash
   python3 scripts/gen_data.py 8 16        # 生成 shape=(8, 16) 的 x.bin、y.bin
   ```

2. **执行算子**：编译部署完成后，在昇腾环境运行业务可执行程序，将算子输出写入 `output/z.bin`。

3. **校验结果**（将 `z.bin` 与 `x + y` 期望值对比，容差 1e-2）：

   ```bash
   python3 scripts/verify_result.py 8 16   # 输出 PASS / FAIL
   ```

4. **一键测试入口**（生成数据 + 校验）：

   ```bash
   python3 scripts/run_test.py 8 16
   ```

## 实现说明

- **Host 侧**：`op_host/add_custom.cpp` 完成算子注册（输入 `x`、`y`，输出 `z`，float16/ND）、shape 推导（输出形状与输入一致）以及 tiling 计算（根据输入元素总数 totalLength 与分块数 tileNum 下发 tiling 数据）。
- **Kernel 侧**：`op_kernel/add_custom.cpp` 采用 Ascend C `KernelAdd` 类实现，使用 TPipe 管理内存、双缓冲（BUFFER_NUM=2）流水化 `CopyIn → Compute → CopyOut` 三个阶段，核心计算调用向量加法指令 `Add(zLocal, xLocal, yLocal, tileLength)` 完成 float16 逐元素相加。
