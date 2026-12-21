# add_custom 算子工程

## 算子功能

add_custom 对两个输入张量 x、y 执行逐元素加法，返回结果张量 z，数学公式为 z = x + y。

- 输入：x、y，Shape 均为 2 维，如 [N2, N1]
- 输出：z，Shape 与输入相同
- 数据类型：float16
- 数据格式：ND

## 适用环境

- CANN Toolkit（需设置 ASCEND_TOOLKIT_HOME）
- Ascend NPU 硬件或仿真环境
- 支持 bprun 编译工具链

## 目录结构

```
add_custom/
├── build.sh              # 构建入口
├── CMakeLists.txt        # 构建配置
├── README.md
├── op_host/             # Host 侧实现
│   ├── add_custom_op_host.cpp
│   ├── add_custom_tiling.h
│   └── CMakeLists.txt
├── op_kernel/            # Kernel 侧实现
│   ├── add_custom_kernel.h
│   ├── add_custom_kernel.cpp
│   └── CMakeLists.txt
└── scripts/             # 测试与验证脚本
    ├── test_add_custom.py
    └── verify_add_custom.sh
```

## 编译命令

```bash
# 1. 设置 CANN 环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 执行构建
chmod +x build.sh
./build.sh
```

编译产物输出至 `install/` 目录。

## 验证方法

```bash
chmod +x scripts/verify_add_custom.sh
./scripts/verify_add_custom.sh
```

或直接运行 Python 测试：

```bash
python3 scripts/test_add_custom.py
```

测试用例覆盖：
- 基本加法功能正确性（与 CPU 参考结果对比，rtol=1e-3）
- 输出 Shape 一致性