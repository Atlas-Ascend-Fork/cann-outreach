# add_custom 算子工程

## 算子功能

`add_custom` 算子对两个输入张量 `x`、`y` 执行逐元素加法运算，返回结果张量 `z`，数学公式为：

```
z = x + y
```

### 张量规格

- **维度**: 2 维，Shape 为 `[N2, N1]`
- **数据类型**: float16
- **数据格式**: ND
- **约束**: x、y、z 形状相同

## 适用环境

| 项目 | 要求 |
|------|------|
| 硬件平台 | 华为 Ascend NPU（如 910B 系列） |
| 操作系统 | Ubuntu 20.04/22.04 或 EulerOS |
| Ascend Toolkit | ≥ 7.0（需设置 `ASCEND_TOOLKIT_HOME` 环境变量） |
| CMake | ≥ 3.16 |
| 编译器 | 支持 C++17 的 GCC |

### 环境变量配置

```bash
# 安装 Ascend Toolkit 后设置
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
export PATH=$ASCEND_TOOLKIT_HOME/bin:$PATH
export LD_LIBRARY_PATH=$ASCEND_TOOLKIT_HOME/lib64:$LD_LIBRARY_PATH
```

## 工程目录结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom_impl.cpp   # Host 侧算子入口
│   └── add_custom_tiling.cpp # Tiling 配置
├── op_kernel/                # Kernel 侧实现
│   └── add_custom.cpp         # Kernel 侧加法算子
├── scripts/                  # 辅助脚本与测试
│   └── test_add_custom.py     # Python 测试脚本
├── build.sh                  # 构建入口脚本
├── CMakeLists.txt            # CMake 构建配置
└── README.md                 # 本文档
```

## 编译命令

```bash
# 方法一：使用构建脚本
./build.sh

# 方法二：手动 CMake 构建
mkdir build && cd build
cmake ..
make -j$(nproc)
```

构建成功后在 `build/` 目录生成算子二进制文件。

## 验证方法

### 1. 使用 Python 测试脚本

```bash
cd scripts
python3 test_add_custom.py
```

脚本将：
- 生成随机 float16 测试数据
- 在 NPU 上执行 add_custom 算子
- 与 CPU 计算结果对比
- 输出验证结果（PASS/FAIL）

### 2. 手动验证

1. 准备两个 shape 为 `[N2, N1]` 的 float16 张量 x、y
2. 在 Ascend NPU 上执行 add_custom 算子得到 z
3. 在 CPU 上用 NumPy 计算 `x + y`
4. 对比两者差异（误差应 < 1e-5）

## 注意事项

- 确保 Ascend NPU 驱动已正确安装
- 运行前需执行 `source set_env.sh`（Ascend 环境配置脚本）
- 如遇到编译错误，检查 `ASCEND_TOOLKIT_HOME` 环境变量是否正确指向 Ascend Toolkit 安装目录