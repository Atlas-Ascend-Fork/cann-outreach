# AddCustom 算子工程

## 算子功能

AddCustom 算子实现两个输入张量的逐元素加法运算，数学公式为：

```
z = x + y
```

### 输入输出规格

| 参数 | 描述 | Shape | 数据类型 | 数据格式 |
|------|------|-------|----------|----------|
| x | 输入张量 1 | [N2, N1] | float16 | ND |
| y | 输入张量 2 | [N2, N1] | float16 | ND |
| z | 输出张量 | [N2, N1] | float16 | ND |

### 约束条件

- 输入 x 和 y 的 shape 必须相同
- Shape 必须为 2 维
- 数据类型必须为 float16

## 适用环境

- **硬件平台**: Ascend NPU
- **操作系统**: Linux (Ubuntu 18.04/20.04 或 EulerOS)
- **CANN 版本**: 7.0 及以上
- **Python 版本**: 3.7+
- **依赖库**: 
  - numpy
  - Ascend CANN Toolkit
  - ACL (Ascend Computing Language)

## 目录结构

```
add_custom/
├── op_host/              # Host 侧实现
│   ├── add_custom_host.cpp    # 主实现文件
│   ├── add_custom_tiling.h   # Tiling 数据定义
│   └── add_custom_platform.cpp # 平台能力定义
├── op_kernel/           # Kernel 侧实现
│   └── add_custom_kernel.cpp  # 核函数实现
├── scripts/             # 辅助脚本
│   └── test_add_custom.py     # 测试脚本
├── build.sh             # 构建入口脚本
├── CMakeLists.txt       # CMake 构建配置
└── README.md            # 项目说明文档
```

## 编译命令

### 1. 环境准备

确保已安装 CANN Toolkit 并配置环境变量：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 2. 编译算子

```bash
cd add_custom
chmod +x build.sh
./build.sh
```

编译完成后，生成的库文件位于 `out/lib/` 目录。

### 3. 手动编译（可选）

如果需要手动编译，可以执行以下步骤：

```bash
mkdir -p build out
cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)
make install
```

## 验证方法

### 1. 运行测试脚本

```bash
cd add_custom/scripts
python3 test_add_custom.py
```

测试脚本会执行以下步骤：
1. 创建随机输入的 float16 张量
2. 调用 AddCustom 算子执行加法运算
3. 将结果与 numpy 计算的期望值比较
4. 输出测试结果（PASS/FAIL）

### 2. 验证标准

- 最大误差不超过 1e-3
- 输出 shape 与输入一致
- 数据类型为 float16

### 3. 性能测试（可选）

如需进行性能测试，可以使用 CANN 提供的性能分析工具：

```bash
msprof --application="python3 test_add_custom.py" --output=./prof_data
```

## 注意事项

1. 确保 CANN 环境变量已正确配置
2. 确保 NPU 设备可用且驱动正常
3. 测试前请确认设备状态：`npu-smi info`
4. 首次编译可能需要较长时间，请耐心等待

## 常见问题

### Q: 编译时找不到头文件

A: 请检查 CANN 环境变量是否正确配置，确保 `ASCEND_HOME_PATH` 指向正确的安装路径。

### Q: 运行时找不到设备

A: 请使用 `npu-smi info` 检查设备状态，确保设备驱动已正确安装。

### Q: 测试结果不一致

A: 请检查输入数据是否正确，以及 CANN 版本是否与算子要求一致。

## 许可证

Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0.