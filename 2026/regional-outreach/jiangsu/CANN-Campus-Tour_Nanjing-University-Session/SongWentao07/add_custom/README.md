# add_custom 算子工程

## 算子概述

**算子名称**: add_custom  
**功能**: 对两个输入张量执行逐元素加法运算  
**数学公式**: z = x + y  
**输入**: x, y (2维张量，Shape: [N2, N1])  
**输出**: z (2维张量，Shape: [N2, N1])  
**数据类型**: float16  
**数据格式**: ND  

## 适用环境

### 硬件要求
- Ascend 310P / 910 AI 处理器
- NPU 设备驱动已安装

### 软件要求
- CANN 工具包 (版本 6.0 及以上)
- Python 3.7+
- NumPy
- CMake 3.10+
- GCC 7.3+ 或兼容编译器

### 环境变量配置
```bash
# 设置 CANN 路径
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest

# 或使用配置脚本
source scripts/setup_env.sh
```

## 工程结构

```
add_custom/
├── op_host/              # Host 侧代码
│   ├── add_custom.cpp          # 算子主实现
│   ├── add_custom_tiling.h     # Tiling 参数定义
│   └── add_custom_tiling.cpp   # Tiling 函数实现
├── op_kernel/           # Kernel 侧代码
│   ├── add_custom_kernel.h     # Kernel 模板类定义
│   ├── add_custom_kernel.cpp   # Kernel 主实现
│   └── add_custom_kernel_op.cpp # Kernel 算子定义
├── scripts/            # 测试和验证脚本
│   ├── test_add_custom.py     # Python 功能测试
│   ├── run_verification.sh    # 自动化验证
│   └── setup_env.sh            # 环境配置
├── build.sh           # 构建入口脚本
├── CMakeLists.txt      # CMake 构建配置
└── README.md           # 本文档
```

## 编译命令

### 1. 配置开发环境
```bash
source scripts/setup_env.sh
```

### 2. 编译算子
```bash
# 默认编译（Release 版本）
./build.sh

# 调试版本
./build.sh --debug

# 清理后重新编译
./build.sh --clean

# 指定构建目录
./build.sh --build-dir ./my_build

# 显示帮助
./build.sh --help
```

### 3. 编译产物
编译完成后，生成以下文件：
- `build/op_host/libadd_custom.so` - Host 侧库
- `build/op_kernel/libadd_custom_kernel.so` - Kernel 侧库
- `build/include/add_custom/` - 头文件

## 验证方法

### 1. 快速验证（单个 Shape）
```bash
python3 scripts/test_add_custom.py --device 0 --shape 32 64 --dtype float16
```

### 2. 完整验证（多个 Shape）
```bash
./scripts/run_verification.sh --device 0
```

### 3. 自定义测试参数
```bash
python3 scripts/test_add_custom.py \
    --device 0 \
    --shape 64 128 \
    --dtype float16 \
    --seed 123 \
    --rtol 1e-3 \
    --atol 1e-3
```

### 4. 验证报告
完整验证会生成报告文件：
```
verification_report_YYYYMMDD_HHMMSS.txt
```

报告包含：
- 测试配置信息
- 功能测试结果
- 性能测试结果（如果可用）
- 验证状态（通过/失败）

## 测试说明

### 测试数据
- 默认测试 Shape: [32, 64], [64, 128], [128, 256]
- 数据类型: float16
- 随机种子: 42（可配置）
- 误差容忍度: rtol=1e-3, atol=1e-3

### 验证标准
- NPU 计算结果与 CPU 参考结果一致
- 最大误差不超过容忍度
- 所有测试 Shape 均通过

### 故障排查
如果测试失败，请检查：

1. **环境问题**:
   ```bash
   # 检查 CANN 安装
   echo $ASCEND_HOME_PATH
   
   # 检查 NPU 设备
   npu-smi info
   
   # 检查 Python 依赖
   python3 -c "import numpy; import acl"
   ```

2. **编译问题**:
   ```bash
   # 检查编译产物
   ls -l build/op_host/
   ls -l build/op_kernel/
   
   # 重新编译
   ./build.sh --clean
   ```

3. **运行时错误**:
   - 查看错误日志输出
   - 确认输入 Shape 和数据类型正确
   - 检查 NPU 设备状态

## 性能优化

### Tiling 策略
- 将 2D 张量视为 1D 连续内存
- 根据核数将数据均分到各核
- 支持单核处理能力限制下的二次分块

### 内存访问优化
- 使用 Global Memory 直接访问（简化版）
- 支持 Local Memory 分块处理（可扩展）
- 减少内存传输开销

### 并行计算
- 充分利用多核并行能力
- 动态核数分配
- 负载均衡优化

## 扩展开发

### 添加新的数据类型
1. 修改 `op_host/add_custom.cpp` 中的 `InferDataType` 函数
2. 更新 `op_kernel/add_custom_kernel.h` 中的数据类型处理
3. 重新编译算子

### 支持更高维张量
1. 修改 `op_host/add_custom_tiling.cpp` 中的 Shape 验证逻辑
2. 更新 Tiling 策略以支持多维分块
3. 修改 Kernel 侧索引计算逻辑

### 添加算子属性
1. 在 `op_host/add_custom.cpp` 中定义属性
2. 在 Tiling 函数中读取属性
3. 在 Kernel 侧使用属性参数

## 常见问题

**Q: 编译时找不到 CANN 头文件？**  
A: 检查 `ASCEND_HOME_PATH` 环境变量是否正确设置，确认 CANN 工具包已安装。

**Q: 运行时提示 NPU 设备不可用？**  
A: 运行 `npu-smi info` 检查设备状态，确认设备驱动已正确安装。

**Q: 测试结果误差不一致？**  
A: float16 精度有限，适当调整 `rtol` 和 `atol` 参数，或使用 float32 进行测试。

**Q: 如何测试不同 Shape 的性能？**  
A: 使用 `--shape` 参数指定 Shape，或创建自定义性能测试脚本。

## 技术支持

如遇到问题，请：
1. 查看本文档的故障排查部分
2. 检查 CANN 文档：$ASCEND_HOME_PATH/docs
3. 联系技术支持团队

## 版本历史

- v1.0.0 (2026-12-13): 初始版本，支持 float16 类型的 2D 张量加法

## 许可证

Copyright (c) 2026. All rights reserved.