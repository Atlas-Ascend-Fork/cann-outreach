# Relu 算子（AscendC）

基于 AscendC 框架开发的 Relu 激活算子，逐元素计算 `y = max(x, 0)`。

## 算子功能

- **输入**：`x`，4 维张量（如 `[N4, N3, N2, N1]`），数据类型 `float16`，数据格式 `ND`
- **输出**：`y`，与输入同形状、同类型
- **计算规则**：`y[i] = max(x[i], 0)`，负数置 0，正数保持不变
- **多核并行**：输入数据均分到多个 AI Vector Core，采用双缓冲（ping-pong）流水；核心计算使用 `Maxs(y, x, 0, count)` 向量指令

## 适用环境

- 鲲鹏/x86_64 Linux 主机
- 昇腾 AI 处理器（Ascend C，AI Vector Core）
- CANN Toolkit 7.0 及以上版本（含 `ascendc_library` CMake 支持）
- Python 3（仅验证脚本使用 numpy）

## 工程结构

```
Relu/
├── op_host/            # Host 侧
│   ├── relu.cpp        # 算子注册、shape 推导、tiling 实现
│   └── relu_tiling.h   # tiling 数据结构
├── op_kernel/          # Kernel 侧
│   └── relu.cpp        # AscendC kernel 实现
├── scripts/            # 辅助与验证脚本
│   ├── gen_data.py     # 生成测试输入
│   ├── verify.py       # 输出比对验证
│   └── run.sh          # 端到端验证入口
├── build.sh            # 构建入口
├── CMakeLists.txt      # 构建配置
└── README.md
```

## 编译命令

```bash
cd Relu
chmod +x build.sh
./build.sh /usr/local/Ascend/ascend-toolkit/latest   # 传入 CANN 包路径，缺省为该路径
```

构建产物输出在 `build_out/` 目录。

## 验证方法

```bash
# 1. 生成测试输入数据（默认形状 [16,16,16,16]，可传参指定 4 维形状）
python3 scripts/gen_data.py 16 16 16 16

# 2. 编译并运行算子后，用 verify.py 比对算子输出与 numpy 参考结果
python3 scripts/verify.py data/output_y.bin 16 16 16 16

# 或使用端到端脚本：生成数据 -> 运行算子 -> 比对
./scripts/run.sh <算子可执行程序> 16 16 16 16
```

验证通过会输出 `PASS: Relu output matches reference`，否则打印最大误差及失配位置。
