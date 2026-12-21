# add_custom 自定义算子（Ascend C）

逐元素加法算子：`z = x + y`。

- 算子名：`AddCustom`（opp 包名 `add_custom`，kernel 函数 `add_custom`）
- 输入 `x`、`y`，输出 `z`，均为 **二维 [N2, N1]、float16、ND** 格式
- 目标芯片：**Ascend 910B**（`ascend910b`；其他芯片需在 `op_host/add_custom_def.cpp` 的 `AddConfig` 中追加，并通过 `build.sh -c <soc>` 指定）

## 1. 文件清单

```
add_custom/
├── CMakeLists.txt                  # 工程入口（npu_op_package，包名 add_custom，默认 soc=ascend910b）
├── build.sh                        # 编译/打包一键脚本
├── op_host/                        # host 侧
│   ├── CMakeLists.txt              #   tiling 动态库 + aclnn 接口库 + graph 库 + 打包
│   ├── add_custom_def.cpp          #   算子原型（float16 / ND / AutoContiguous，ascend910b）
│   ├── add_custom_infershape.cpp   #   shape/dtype 推导（输出 = 输入 x，校验 x/y 形状一致）
│   └── add_custom_tiling.cpp       #   TilingFunc：totalLength、tileLength、blockDim=8、workspace=0
├── op_kernel/                      # device 侧（Ascend C）
│   ├── CMakeLists.txt
│   ├── add_custom.h                #   Kernel 类：多核切分 + 分块 + 尾块 + 双缓冲流水线
│   ├── add_custom.cpp              #   __global__ 入口 add_custom
│   ├── add_custom_tiling_data.h    #   AddCustomTilingData 结构（host/kernel 共用）
│   └── add_custom_tiling_key.h     #   模板参数（仅 C_DT_FLOAT16）
└── scripts/                        # 辅助与验证脚本
    ├── gen_data.py                 #   生成 x/y/z_golden 验证数据（.bin，ND 行优先）
    ├── verify_result.py             #   结果 vs golden 精度比对（MERE/MARE）
    └── test_add_custom.py           #   端到端验证（NPU 运行 + 精度校验，无 NPU 时退化自校验）
```

## 2. 实现思路

### 2.1 Tiling（host 侧）

host 侧只传两个标量，把切分细节留在 kernel：

| 字段 | 含义 |
|---|---|
| `totalLength` | x 的总元素数（shape 各维相乘） |
| `tileLength` | 单核内每块元素数，固定 1024（float16 下每块 2KB；双缓冲 ×3 队列仅占 12KB，远小于 910B 单核 256KB UB） |

另设 `SetBlockDim(8)`（启动 8 个 AI 核）、workspace = 0。

### 2.2 Kernel（device 侧）

两级切分 + 流水线：

1. **多核切分（余数分摊）**：`base = totalLength / blockNum`，`rem = totalLength % blockNum`；前 `rem` 个核各处理 `base+1` 个元素，其余核处理 `base` 个。每核区间连续、无遗漏、无重叠。
2. **单核内分块**：`tileNum = ceil(blockLen / tileLength)`；第 `i` 块有效长度 `curLen = min(tileLength, blockLen - i*tileLength)` —— 即**尾块边界**：最后一块只搬运/计算 `curLen` 个元素，UB buffer 按 `tileLength` 上限分配、只用前 `curLen`，不越界。
3. **流水线（双缓冲）**：`TQue` 深度 2，`CopyIn(DataCopy GMEM→UB) → Compute(AscendC::Add) → CopyOut(DataCopy UB→GMEM)` 逐块推进，copy 单元与向量单元并行。

特例：`totalLength < blockNum` 时部分核 `blockLen = 0`、`tileNum = 0`，直接空转，安全。

### 2.3 精度

float16 逐元素加法，`AscendC::Add` 直接以 float16 运算。比对标准采用社区阈值：`MERE < 2^-10` 且 `MARE < 10×2^-10`（golden 以 float64 求和后转 float16）。

## 3. 适用环境

| 项 | 要求 |
|---|---|
| 操作系统 | Linux（x86_64 或 aarch64） |
| CANN | 8.x 或 9.x（host 库目录自适应 `x86_64-linux/` / `aarch64-linux/` / `host-libs/`） |
| 芯片 | Ascend 910B（`ascend910b`）。其他芯片需在 `add_custom_def.cpp` 的 `AddConfig` 中追加，并 `build.sh -c <soc>` |
| 编译器工具链 | CANN 自带 CANN-C++ 编译器（`find_package(ASC)` 由 `ASCEND_HOME_PATH` 解析） |
| 环境变量 | `ASCEND_HOME_PATH` 指向 CANN 根目录（build.sh 缺省回退 `/usr/local/Ascend/cann`） |
| 验证依赖 | Python3 + numpy；端到端验证另需 NPU 设备（`npu-smi info` 可见）与已安装的算子包 |

> 本包按任务要求**未在本机编译、运行或测试**（本机无 CANN 环境），以上为环境假设声明。

## 4. 编译命令

```bash
cd add_custom
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest   # 按实际路径调整

bash build.sh                 # 配置 + 编译 + 打包（默认 soc=ascend910b）
bash build.sh -j8             # 指定 8 线程编译
bash build.sh -c ascend910    # 指定其他芯片（需先在 def 中追加 AddConfig）
bash build.sh --make_clean    # 清理 build/ 与 build_out/
```

成功标志：输出 `构建成功!`，且存在：
- `build/op_kernel/.../binary/ascend910b/*.o`（kernel 二进制）
- `build/custom_opp_add_custom_*.run`（安装包）

## 5. 验证方法

### 5.1 安装算子包（NPU 验证前置）

```bash
bash build/custom_opp_add_custom_*.run --install-path=$ASCEND_HOME_PATH/opp
```

### 5.2 生成验证数据

```bash
python3 scripts/gen_data.py                      # 默认 5 组形状（含对齐/非对齐/尾块/极小/较大）
python3 scripts/gen_data.py --shape 3 100 --out ./data --seed 7   # 自定义形状
```

输出 `./data/<n2>x<n1>/{x.bin, y.bin, z_golden.bin}`（ND 行优先、little-endian）。

### 5.3 端到端验证（NPU 真机）

```bash
python3 scripts/test_add_custom.py
```

脚本在 NPU 上运行 AddCustom，回写 `z.bin` 到 `./data/result/<形状>/`，并自动调用精度比对。无 NPU 或算子包未安装时退化为 CPU 自校验并明确提示。

### 5.4 仅比对结果与 golden

```bash
python3 scripts/verify_result.py --result-dir ./data/result --golden-dir ./data
# 或单文件比对：
python3 scripts/verify_result.py --result ./data/result/8x2048/z.bin --golden ./data/8x2048/z_golden.bin
```

判定标准：`MERE < 2^-10` 且 `MARE < 10×2^-10`，退出码 0 表示全部通过。

## 6. 覆盖用例说明

| 形状 | 元素数 | 验证点 |
|---|---|---|
| [8, 2048] | 16384 | 对齐形状，每核 2 个完整 tile |
| [3, 100] | 300 | 跨核非对齐：余数分摊（300 = 4×38 + 4×37） |
| [10, 1200] | 12000 | 核内尾块：每核 1500 = 1024 + 476 |
| [1, 1] | 1 | 单元素极小形状 |
| [64, 1000] | 64000 | 较大形状 |