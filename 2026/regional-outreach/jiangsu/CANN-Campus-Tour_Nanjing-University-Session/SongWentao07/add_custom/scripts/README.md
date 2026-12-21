# add_custom 算子测试脚本

本目录包含 add_custom 算子的测试和验证脚本。

## 脚本列表

### 1. test_add_custom.py
Python 功能测试脚本，用于验证算子计算正确性。

**功能**:
- 生成随机测试数据
- 在 NPU 上执行算子计算
- 与 CPU 参考结果对比
- 输出测试结果

**使用方法**:
```bash
python3 test_add_custom.py [选项]

选项:
  --device <id>      NPU 设备 ID (默认: 0)
  --shape <N2> <N1>  输入张量形状 (默认: 32 64)
  --dtype <type>     数据类型: float16, float32 (默认: float16)
  --seed <seed>     随机种子 (默认: 42)
  --rtol <tol>      相对误差容忍度 (默认: 1e-3)
  --atol <tol>      绝对误差容忍度 (默认: 1e-3)

示例:
  python3 test_add_custom.py --device 0 --shape 64 128 --dtype float16
```

### 2. run_verification.sh
Shell 验证脚本，自动化执行完整验证流程。

**功能**:
- 检查编译产物
- 执行多个 Shape 的功能测试
- 执行性能测试（可选）
- 生成验证报告

**使用方法**:
```bash
./run_verification.sh [选项]

选项:
  --build-dir <path>  构建目录路径 (默认: ./build)
  --device <id>      NPU 设备 ID (默认: 0)
  --quick            快速模式，仅运行基本功能测试
  -h, --help        显示帮助信息

示例:
  ./run_verification.sh --device 0 --quick
```

### 3. setup_env.sh
环境配置脚本，用于设置 CANN 开发环境。

**功能**:
- 检查 CANN 工具包安装
- 设置环境变量
- 检查 Python 依赖
- 验证 NPU 设备可用性

**使用方法**:
```bash
source scripts/setup_env.sh
```

**注意**: 使用 `source` 而非直接执行，以便环境变量在当前 shell 中生效。

## 测试流程

1. **环境配置**: 运行 `source scripts/setup_env.sh` 配置开发环境
2. **编译算子**: 运行 `./build.sh` 编译算子
3. **功能测试**: 运行 `python3 scripts/test_add_custom.py` 测试基本功能
4. **完整验证**: 运行 `./scripts/run_verification.sh` 执行完整验证

## 测试数据说明

- 默认测试 Shape: [32, 64], [64, 128], [128, 256]
- 数据类型: float16 (默认), float32 (可选)
- 随机种子: 42 (可配置，用于复现测试结果)
- 误差容忍度: rtol=1e-3, atol=1e-3 (float16 精度)

## 故障排查

如果测试失败，请检查:

1. **环境问题**:
   - 确认 CANN 工具包已正确安装
   - 确认环境变量已设置 (`source scripts/setup_env.sh`)
   - 确认 NPU 设备可用 (`npu-smi info`)

2. **编译问题**:
   - 确认算子已编译 (`./build.sh`)
   - 确认编译产物存在 (`build/op_host/add_custom.so`)

3. **运行时错误**:
   - 检查 NPU 设备状态 (`npu-smi info`)
   - 查看日志输出，定位错误信息
   - 确认输入 Shape 和数据类型正确

## 性能测试

性能测试脚本 `benchmark_add_custom.py` (可选) 可用于测量算子性能:

```bash
python3 benchmark_add_custom.py --device 0 --shape 128 256 --dtype float16
```

输出指标:
- 执行时间 (ms)
- 吞吐量 (GB/s)
- 核利用率 (%)