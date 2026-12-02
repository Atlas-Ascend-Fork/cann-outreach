# add_custom 算子

基于 **Ascend C** 实现的逐元素加法算子。

## 算子说明

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `add_custom` |
| 功能 | 逐元素加法 `z = x + y` |
| 输入 | `x`, `y`：float16 张量，2 维 shape `[N1, N2]`，ND 格式 |
| 输出 | `z`：与输入同 shape 的 float16 张量，ND 格式 |

## 目录结构

```
add_custom/
├── op_kernel/
│   └── add_custom.cpp         # Ascend C kernel 实现（分核/搬运/计算/搬出）
├── op_host/
│   ├── add_custom_tiling.h    # tiling 数据结构定义
│   ├── add_custom_tiling.cpp  # tiling 计算与注册（TilingFunc）
│   └── add_custom.cpp         # shape/dtype 推导与算子注册
├── scripts/
│   ├── gen_data.py            # 生成测试数据 x.bin / y.bin / golden.bin
│   └── verify_result.py       # 对比 result.bin 与 golden.bin
├── CMakeLists.txt
├── build.sh
└── README.md
```

## 编译

依赖已安装的 CANN Toolkit（默认路径 `/usr/local/Ascend/ascend-toolkit/latest`，可通过环境变量 `ASCEND_CANN_PACKAGE_PATH` 覆盖）。

```bash
# CPU 仿真模式（默认）
bash build.sh cpu

# NPU 模式（需 Ascend 硬件）
bash build.sh npu
```

手动 CMake 编译：

```bash
mkdir -p build && cd build
cmake .. -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest -DASCEND_CPU_ONLY=ON
make -j8
```

## 运行与验证

```bash
# 1. 生成测试数据（data/x.bin, y.bin, golden.bin）
python3 scripts/gen_data.py

# 2. 运行算子可执行文件，输出写至 data/result.bin
#    （具体运行方式依 CANN 版本附带的仿真运行工具而定）

# 3. 校验结果
python3 scripts/verify_result.py
```

## 实现说明

- Kernel 采用 **double buffer**（`BUFFER_NUM=2`）流水优化，主流程为 CopyIn → Add → CopyOut 循环。
- 数据按 `GetBlockNum()` 分核，每核处理 `totalLength / blockDim` 个元素，再分 `tileNum` 次循环搬运。
- Host 侧 tiling 计算使用 `PlatformAscendC` 获取 AI Core（AIV）数量，并设置 `SetBlockDim`。
- shape 推导：`z` 与 `x` 同 shape；dtype 推导：`z` 与 `x` 同类型（float16）。
