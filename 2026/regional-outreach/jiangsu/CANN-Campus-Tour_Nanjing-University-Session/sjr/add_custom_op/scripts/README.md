# 脚本目录说明

## 文件列表

### verify_add_custom.py

算子验证脚本，用于测试 `add_custom` 算子的正确性。

**功能：**
- 生成随机测试数据（float16 类型）
- 执行算子计算
- 与 NumPy 参考结果对比

**使用方法：**
```bash
cd scripts
python3 verify_add_custom.py
```

**测试用例：**
- 小规模：32×32
- 中规模：256×256
- 大规模：1024×1024

**验证标准：**
- 输出形状与输入一致
- 输出数据类型为 float16
- 数值误差小于 1e-3

## 依赖要求

- Python 3.6+
- NumPy

安装依赖：
```bash
pip3 install numpy
```

## 注意事项

- 实际部署时需要加载编译后的算子库（`.so` 文件）
- 当前脚本使用 NumPy 模拟算子行为用于验证逻辑
- 完整验证需要配置 CANN 环境和算子加载代码