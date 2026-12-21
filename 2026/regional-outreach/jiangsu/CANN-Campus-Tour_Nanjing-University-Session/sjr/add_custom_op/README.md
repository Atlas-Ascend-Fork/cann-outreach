# add_custom 算子工程

## 算子功能

`add_custom` 是一个逐元素加法算子，对两个输入张量执行元素级加法运算：

$$z = x + y$$

**算子规格：**
- **输入：** `x`、`y`（2 维张量，形状 `[N2, N1]`）
- **输出：** `z`（2 维张量，形状 `[N2, N1]`）
- **数据类型：** float16
- **数据格式：** ND

## 适用环境

- **硬件平台：** 华为 Ascend NPU（Ascend 310/910 系列）
- **CANN 版本：** 7.0 及以上
- **编程语言：** Ascend C
- **操作系统：** Linux（Ubuntu 18.04/20.04 或 EulerOS）
- **依赖：** CANN Toolkit（含 Ascend C 编译器 `ascendc`）

## 目录结构

```
add_custom_op/
├── op_kernel/          # Kernel 侧实现（Ascend C 设备代码）
│   └── add_custom.cpp
├── op_host/             # Host 侧实现（算子注册与 Tiling）
│   ├── add_custom_host.cpp
│   └── add_custom_tiling.h
├── scripts/             # 辅助与验证脚本
│   └── verify_add_custom.py
├── build.sh             # 构建入口脚本
├── CMakeLists.txt     # CMake 构建配置
└── README.md            # 本说明文件
```

## 编译命令

在工程根目录下执行：

```bash
# 方式一：使用构建脚本（推荐）
./build.sh

# 方式二：直接使用 CMake
mkdir -p build && cd build
cmake ..
make -j$(nproc)
```

构建产物位于 `build/` 目录下，包括：
- `libadd_custom.so`：算子动态链接库
- `add_custom_out`：算子二进制（可执行）

## 验证方法

### 方法一：使用验证脚本

```bash
cd scripts
python3 verify_add_custom.py
```

该脚本会生成测试数据（float16 随机张量），调用算子执行加法，并与 NumPy 参考结果对比。

### 方法二：手动验证

1. **准备测试数据：** 生成两个 `[N2, N1]` 形状的 float16 张量
2. **执行算子：** 将输入张量送入算子，获取输出 `z`
3. **结果对比：** 使用 NumPy 计算 `z_ref = x.astype(np.float32) + y.astype(np.float32)`，将输出与参考结果对比，误差应在 float16 精度范围内（`atol=1e-3`）

### 验证标准

- 输出形状与输入一致：`[N2, N1]`
- 输出数据类型为 float16
- 数值误差小于 `1e-3`（float16 精度）