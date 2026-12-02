# AddCustom — 自定义算子

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

- **算子名称**：`add_custom`
- **数学公式**：`z = x + y`
- **输入**：`x`、`y`，数据类型 `float16`，数据格式 `ND`
- **输出**：`z`，数据类型 `float16`，数据格式 `ND`
- **Shape**：2 维 `[N2, N1]`
- **实现框架**：Ascend C

## 目录结构

```
add_custom/
├── CMakeLists.txt              # 构建配置（ASC 编译，--npu-arch=dav-2201）
├── run.sh                      # 编译 → 生成数据 → 运行 → 精度验证 一键脚本
├── op_host/
│   ├── add_custom_host.asc     # Host 端: ACL 初始化 / Tiling 计算 / 核函数调用
│   └── data_utils.h            # 二进制文件读写工具
├── op_kernel/
│   ├── add_custom_kernel.asc   # Ascend C Kernel 实现
│   └── add_custom_tiling.h     # Tiling 常量与结构体（kernel 与 host 共用）
└── scripts/
    ├── gen_data.py             # 生成 float16 测试输入 + golden 参考结果
    ├── golden.py               # golden 计算（float32 计算后舍入回 float16）
    └── verify_result.py        # NPU 输出与 golden 的精度比对
```

## 实现要点

1. **多核并行**：Host 端按 `TILE_LENGTH=8192` 个元素为一个 tile 划分总任务，
   再按可用 Vector Core 数分配到各 block。每个 block 处理一段连续区间，
   偏移量为 `blockIdx * numPerBlock`，最后一个 block 单独处理尾块。
2. **双缓冲**：输入 `x`/`y` 与输出 `z` 各使用一路双缓冲队列，
   `CopyIn → Compute → CopyOut` 三段流水，搬运与计算重叠。
3. **向量化计算**：核心计算为单条 `Add<half>(z, x, y, count)` 指令，
   全程无标量循环。
4. **非对齐安全**：使用 `DataCopyPad` 搬运数据，支持元素数非 32 字节
   整数倍的尾块；测试 shape 取 `[128, 100]`（12800 元素，非 8192 整数倍），
   专门覆盖尾块路径。

## 运行方式

```bash
# 前置条件：已安装 CANN Toolkit 并 source set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_HOME_PATH}/set_env.sh

bash run.sh
```

脚本会依次完成：CMake 配置与编译 → 生成 `input/input_x.bin`、
`input/input_y.bin` 与 `output/golden.bin` → 启动 kernel 写出
`output/output.bin` → 与 golden 做精度比对。

## 精度说明

FP16 尾数为 10 位，相对精度约 `9.8e-4`。golden 侧以 float32 完成加法后
舍入回 float16，与 NPU 端结果的差异在 1 ULP 量级，验证脚本取
`rtol=1e-3`、`atol=1e-3`。

## 作者

Cai Qunqun — 河海大学（Hohai University）
2026 江苏昇腾 CANN 高校开发者训练营 · 河海大学专场
