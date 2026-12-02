# add_custom 算子

基于 **Ascend C** 编程语言实现的逐元素加法自定义算子，运行于华为昇腾（Ascend）AI 处理器。

## 算子简介

| 项目 | 说明 |
|------|------|
| 算子名称 | `add_custom` |
| 功能描述 | 对两个输入张量 x、y 执行逐元素加法，返回结果张量 z |
| 数学公式 | `z = x + y` |
| 输入 | `x`（float16 张量）、`y`（float16 张量） |
| 输出 | `z`（float16 张量） |
| Shape 形状 | 2 维，如 `[N2, N1]` |
| 数据类型 | float16 |
| 数据格式 | ND |

## 工程结构

```
add_custom/
├── op_kernel/
│   └── add_custom.cpp        # Ascend C 核函数实现（device 侧）
├── op_host/
│   ├── add_custom_tiling.h   # tiling 数据结构定义
│   └── add_custom.cpp        # 算子注册 + tiling 函数（host 侧）
├── CMakeLists.txt            # CMake 构建配置
├── build.sh                  # 一键编译脚本
└── README.md
```

## 实现原理

- **device 侧（op_kernel）**：`KernelAddCustom` 类按标准 **CopyIn → Compute → CopyOut** 三段式流水实现：
  - `CopyIn`：将输入 x、y 的分片从 Global Memory 搬运到 Local Memory；
  - `Compute`：调用 `Add` 接口完成逐元素加法 `z = x + y`；
  - `CopyOut`：将计算结果 z 搬回 Global Memory。
  - 采用双缓冲（`BUFFER_NUM = 2`）并行流水，提高搬运与计算的重叠度。
- **host 侧（op_host）**：
  - `TilingFunc` 读取输入 shape，计算张量总元素个数并写入 tiling 结构，同时设置并行核数与 TilingKey；
  - `AddCustomOp` 完成算子原型注册（输入/输出的数据类型与格式），并绑定 tiling 函数。
- 数据先按 AI Core 核数切分（`blockLength`），核内再按 `tileNum` 分片循环处理，可适配任意 2 维 `[N2, N1]` 的 ND 格式张量。

## 编译

### 环境要求

- 已安装 CANN Toolkit（默认路径 `/usr/local/Ascend/ascend-toolkit/latest`）
- CMake >= 3.16，GCC 支持 C++17

### 编译命令

```bash
# CPU 调试模式（默认，开启 ASCENDC_CPU_DEBUG 宏）
bash build.sh

# 昇腾 NPU 上板模式
RUN_MODE=npu bash build.sh
```

或直接使用 CMake：

```bash
mkdir -p build && cd build
cmake .. -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
make -j8
```

## 使用示例（CPU 调试模式）

以 CANN 样例框架调用为例（需将本算子工程接入官方样例调用代码 `AddCustom`）：

```cpp
// 2 维张量 [8, 16]，float16
auto z = add_custom(x, y);   // z = x + y
```

## 注意事项

1. 若 CANN 安装路径与默认路径不同，请通过 `-DASCEND_CANN_PACKAGE_PATH=<实际路径>` 或环境变量 `ASCEND_TOOLKIT_HOME` 指定；
2. 上板运行（NPU 模式）前，请删除 `CMakeLists.txt` 中的 `add_definitions(-DASCENDC_CPU_DEBUG)`；
3. 当前工程为标准手写形式，可直接编译验证；若需部署到算子库，推荐使用 CANN 提供的算子工程创建工具生成完整工程后打包部署。
