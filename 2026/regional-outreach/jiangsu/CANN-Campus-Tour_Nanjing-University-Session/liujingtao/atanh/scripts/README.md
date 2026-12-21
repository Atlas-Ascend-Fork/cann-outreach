# atanh 算子测试与验证脚本

本目录包含用于测试和验证 atanh 算子正确性的辅助脚本。

## 脚本说明

### 1. generate_test_data.py

生成随机测试数据，用于验证算子功能。

**功能**:
- 生成指定形状的 fp16 随机输入数据
- 计算期望输出（使用 NumPy 的 arctanh）
- 保存输入、期望输出和 shape 信息到二进制文件

**使用方法**:
```bash
# 使用默认 shape [2, 3, 4, 5]
python3 generate_test_data.py

# 指定 shape
python3 generate_test_data.py --shape 4 8 16 32

# 指定输出目录
python3 generate_test_data.py --shape 2 2 4 4 --output-dir my_test_data
```

**输出文件**:
- `input.bin`: 输入数据（fp16 二进制）
- `output_expected.bin`: 期望输出（fp16 二进制）
- `shape.txt`: 形状信息（文本）

### 2. verify_result.py

验证算子输出结果，计算误差统计。

**功能**:
- 读取输入、期望输出和实际输出
- 计算绝对误差和相对误差
- 生成详细的验证报告
- 根据容限判断是否通过验证

**使用方法**:
```bash
# 使用默认容限验证
python3 verify_result.py

# 指定输出目录
python3 verify_result.py --output-dir my_test_data

# 自定义容限
python3 verify_result.py --atol 1e-2 --rtol 1e-2
```

**验证指标**:
- 最大绝对误差（Max absolute error）
- 平均绝对误差（Mean absolute error）
- 最大相对误差（Max relative error）
- 平均相对误差（Mean relative error）

**通过标准**:
满足以下任一条件即视为通过：
- 最大绝对误差 <= atol（默认 1e-3）
- 最大相对误差 <= rtol（默认 1e-3）

## 完整测试流程

```bash
# 1. 生成测试数据
python3 scripts/generate_test_data.py --shape 2 3 4 5 --output-dir test_data

# 2. 运行算子（假设算子已编译并集成到框架）
# 算子运行后应在 test_data/ 目录生成 output.bin

# 3. 验证结果
python3 scripts/verify_result.py --output-dir test_data
```

## 注意事项

1. **输入范围**: 生成的测试数据范围为 [-0.99, 0.99]，避免 atanh 在 |x| >= 1 时的数值问题
2. **数据类型**: 所有数据均为 float16，与算子实现一致
3. **二进制格式**: 使用小端序（little-endian），与 Ascend 设备一致
4. **容限设置**: fp16 精度有限，建议 atol 设置为 1e-3 或更大