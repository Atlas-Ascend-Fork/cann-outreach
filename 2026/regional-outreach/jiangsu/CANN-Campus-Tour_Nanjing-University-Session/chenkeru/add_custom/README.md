# add_custom 自定义算子（Ascend C）

## 1. 算子功能

逐元素加法：**z = x + y**

| 项 | 说明 |
|---|---|
| 算子名 | `add_custom`（C++ 类 `AddCustom`；aclnn 接口 `aclnnAddCustom` / `aclnnAddCustomGetWorkspaceSize`） |
| 输入 | `x`、`y` |
| 输出 | `z` |
| Shape | 二维 `[N2, N1]`（示例 `[8, 2048]`，kernel 自适应任意二维形状，含非对齐） |
| 数据类型 | float16（half） |
| 数据格式 | ND |
| 目标芯片 | Ascend 910B（`ascend910b`） |

## 2. 目录结构（工程根目录仅六项）

```
add_custom/
├── CMakeLists.txt            # 工程构建配置（npu_op_package 入口，包名 add_custom）
├── build.sh                  # 构建入口（cmake 配置 + host/kernel 编译 + 打包 .run）
├── README.md                 # 本文档
├── op_host/                  # Host 侧实现与 tiling 文件
│   ├── CMakeLists.txt        #   tiling 库 / aclnn 接口库 / graph 库构建配置
│   ├── add_custom_def.cpp    #   算子原型（float16 / ND，注册 ascend910b）
│   ├── add_custom_infershape.cpp   # shape/dtype 推导（输出 = 输入 x）
│   └── add_custom_tiling.cpp #   TilingFunc（totalLength / tileLength / blockDim=8）
├── op_kernel/                # Kernel 侧实现（Ascend C）
│   ├── CMakeLists.txt        #   kernel 构建配置
│   ├── add_custom.cpp        #   __global__ kernel 入口
│   ├── add_custom.h          #   Kernel 类（多核切分 + 核内分块 + 尾块 + 双缓冲流水线）
│   ├── add_custom_tiling_data.h    # tiling 数据结构（host/kernel 共用）
│   └── add_custom_tiling_key.h     # tiling 模板参数（仅 C_DT_FLOAT16）
└── scripts/                  # 辅助脚本与测试/验证脚本
    ├── CMakeLists.txt        #   测试程序独立构建配置（依赖已安装的算子包）
    ├── test_aclnn_add_custom.cpp   # NPU 端到端测试（aclnn 两段式调用 + 进程内比对）
    ├── run_test.sh           #   一键验证编排（构建→安装→构建测试→数据→测试→复核）
    ├── gen_data.py           #   辅助：生成 x.bin / y.bin / golden_z.bin
    └── verify_result.py      #   辅助：MERE/MARE 独立复核（z.bin vs golden_z.bin）
```

## 3. 适用环境

| 项 | 要求 / 假设 |
|---|---|
| 操作系统 | Linux（x86_64） |
| CANN | 8.x（已安装 toolkit 并 `source set_env.sh`） |
| 芯片 | Ascend 910B（Ascend910B1/2/3，计算单元 `ascend910b`） |
| 编译器 | CANN 自带 Ascend C 编译器（CMake `find_package(ASC)` 自动定位） |
| 环境变量 | `ASCEND_HOME_PATH` 指向 CANN 安装目录；脚本缺省回退 `/usr/local/Ascend/ascend-toolkit/latest` |
| NPU 设备 | 验证需要（`npu-smi info` 可见设备）；**仅编译不需要** |
| Python | 3.x + numpy（仅 `scripts/` 下数据生成/复核脚本使用） |

> 如实声明：本工程**未在本机编译、运行或测试**（本机无 CANN 环境）。上表为实现所依据的环境假设；
> `op_host/CMakeLists.txt` 已对 8.x/9.x 常见 host 库布局（`x86_64-linux/`、`aarch64-linux/`、`host-libs/`）做了自适应。

## 4. 编译命令

```bash
# 前置：加载 CANN 环境
source $ASCEND_HOME_PATH/set_env.sh

# 构建（cmake 配置 + host/kernel 编译 + 生成 .run 安装包）
cd add_custom
bash build.sh                # 默认 -j8
bash build.sh -j16           # 自定义编译线程数
bash build.sh --make_clean   # 清理 build 产物
```

**成功标志**：输出 `Build completed successfully!`，且存在

- `build/op_kernel/ascendc_kernels/binary/ascend910b/*.o`（kernel 二进制）
- `build/custom_opp_add_custom_*.run`（算子安装包）

**安装算子包**（NPU 验证的前置条件）：

```bash
bash build/custom_opp_add_custom_*.run --install-path=$ASCEND_HOME_PATH/opp
```

## 5. 验证方法

### 5.1 一键 NPU 端到端验证（推荐）

```bash
bash build.sh -t             # 构建 + 安装 + 验证
# 或已完成构建时：
bash scripts/run_test.sh
```

流程：构建算子包（若缺失）→ 安装到 `$ASCEND_HOME_PATH/opp` → 构建测试程序 →
`gen_data.py` 生成数据（`x.bin` / `y.bin` / `golden_z.bin`）→ C++ aclnn 两段式调用运行算子并进程内
MERE/MARE 比对（同时写出 NPU 输出 `z.bin`）→ `verify_result.py` 独立复核。
**最终输出 `[RESULT] PASS` 且退出码为 0 即验证通过。**

### 5.2 手动分步验证

```bash
# 1. 构建并安装算子包（见 §4）

# 2. 构建测试程序
mkdir -p scripts/build && cd scripts/build
cmake -DASCEND_HOME_PATH=$ASCEND_HOME_PATH ..
cmake --build . -- -j 4

# 3. 生成数据（shape [8, 2048]，float16，ND）
python3 ../gen_data.py -o ../data

# 4. 运行 NPU 测试（进程内 MERE/MARE 比对；NPU 输出写入 data/z.bin）
./test_aclnn_add_custom ../data

# 5. 独立复核（z.bin vs golden_z.bin）
python3 ../verify_result.py ../data/z.bin ../data/golden_z.bin --shape 8 2048
```

### 5.3 判定标准

- float16 逐元素加法为精确运算，预期结果：`MERE = 0，MARE = 0，逐元素不一致 = 0`
- 判定阈值（容忍不同实现路径的舍入差异）：`MERE < 1e-3（≈2^-10）` 且 `MARE < 1e-2（≈10×2^-10）`
- 验证其他形状：`gen_data.py --n2 N2 --n1 N1` 生成数据，并同步修改
  `test_aclnn_add_custom.cpp` 顶部 `SIZE_N2/SIZE_N1` 后重新构建（kernel 对任意二维形状、
  含非对齐形状均通过余数分摊 + 尾块截断保证完整处理）

## 6. 实现要点

- **Tiling（host 侧）**：只传两个标量 `totalLength`（总元素数）与 `tileLength`（1024，
  float16 下每块 2KB）；`SetBlockDim(8)` 启动 8 个 AI 核；workspace = 0
- **多核切分**：`base = totalLength / blockNum`，前 `rem = totalLength % blockNum` 个核各多处理
  1 个元素（余数分摊），每核区间连续、无遗漏、无重叠
- **核内分块 + 尾块**：`tileNum = ceil(blockLen / tileLength)`，最后一块有效长度用 `curLen` 截断，
  不越界、不丢元素
- **流水线**：`TQue` 深度 2 双缓冲，`CopyIn（DataCopy GMEM→UB）→ Compute（AscendC::Add）
  → CopyOut（DataCopy UB→GMEM）` 逐块推进
