# add_custom 算子开发工程

## 一、算子功能

使用 **Ascend C** 实现逐元素加法算子 `add_custom`：

```text
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（算子类型 `AddCustom`） |
| 输入 | `x`、`y`，均为 `float16`、ND、二维 `[N2, N1]`，二者形状一致 |
| 输出 | `z`，`float16`、ND、二维 `[N2, N1]`，与 `x` 形状相同 |
| 计算 | 对张量按元素执行 `z[i] = x[i] + y[i]` |
| 数据格式 | ND（连续存储） |

## 二、适用环境

- 操作系统：Linux（aarch64 或 x86_64）
- CANN Toolkit：8.0 及以上，包含 `find_package(ASC ...)` 与 Ascend C 算子工程构建模块
- 目标芯片：Ascend 910B 系列（`ascend910b`）
- 编译工具：CMake >= 3.16、GCC（支持 C++17）、Bash
- 验证脚本：Python 3.8+、NumPy
- 实际编译、安装与运行需要已配置好的 CANN 环境和可用的 Ascend NPU；按题目要求，本次只生成并提交完整工程源文件，不附编译产物，也不在本机执行编译或测试。

## 三、目录结构

工程根目录严格只包含 3 个目录和 3 个文件，共六项：

```text
add_custom/
├── op_host/
│   ├── CMakeLists.txt
│   ├── add_custom_def.cpp        # 算子原型：x、y、z 的 dtype / format / 动态 shape
│   ├── add_custom_infershape.cpp # 输出 shape 与 dtype 推导
│   └── add_custom_tiling.cpp     # 输入校验、总长度与分块参数、BlockDim
├── op_kernel/
│   ├── CMakeLists.txt
│   ├── add_custom.cpp            # Kernel 入口
│   ├── add_custom.h              # 多核切分、双缓冲流水、Add 计算
│   ├── add_custom_tiling_data.h  # Host/Kernel 共用 Tiling 结构
│   └── add_custom_tiling_key.h   # float16 模板路径声明
├── scripts/
│   ├── gen_data.py               # 生成 x.bin、y.bin、golden_z.bin
│   ├── verify_result.py          # 对比实际输出与 golden，输出 PASS/FAIL
│   └── check_delivery.py         # 检查根目录六项与禁止文件
├── build.sh                      # 构建入口
├── CMakeLists.txt                # 构建配置
└── README.md
```

## 四、实现说明

### Host 侧

- `add_custom_def.cpp`：注册 `AddCustom`，输入/输出均为 `DT_FLOAT16`、`FORMAT_ND`，并声明未知 shape 时的格式。
- `add_custom_infershape.cpp`：校验输入为二维且形状一致，令输出 shape 与 `x` 相同；同时推导输出 dtype。
- `add_custom_tiling.cpp`：校验二维等形输入与 `float16` 类型，将 `totalLength = N2 * N1`、`tileLength = 1024` 写入 tiling；启动核数最多 8 个，小张量按元素数降核，空张量退化为 1 核且不做搬运。

### Kernel 侧

- **多核划分**：总元素按核数均分，余数依次分给前 `totalLength % blockNum` 个核，各核处理互不重叠的连续区间。
- **块内处理**：每核按 `tileLength = 1024` 分块，最后一块使用剩余长度，支持任意二维尺寸及非对齐尾块。
- **搬运与计算**：使用 `DataCopyPad` 完成 Global Memory 与 Unified Buffer 间搬运，使用 `AscendC::Add` 计算 `z = x + y`，输入/输出队列采用双缓冲。
- **模板路径**：仅实例化 `float16` 对应 `DT_X` 路径，与 Host 端 tiling key 匹配。

## 五、编译命令

在已安装 CANN 的 Linux 环境中执行：

```bash
cd add_custom
source /usr/local/Ascend/ascend-toolkit/set_env.sh  # 按实际 CANN 安装位置加载环境
bash build.sh
```

`build.sh` 在未设置 `ASCEND_HOME_PATH` 时会依次尝试
`/usr/local/Ascend/cann` 和 `/usr/local/Ascend/ascend-toolkit/latest`。也可以显式指定环境变量：

```bash
ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest \
SOC_VERSION=ascend910b THREADS=8 bash build.sh
```

构建完成后，`build/` 中应生成 `custom_opp_add_custom_*.run` 算子包和
`op_kernel/ascendc_kernels/binary/ascend910b/` 下的 Kernel 目标文件。
安装算子包：

```bash
bash build/custom_opp_add_custom_*.run --install-path="${ASCEND_HOME_PATH}/opp"
```

清理构建输出（`build/` 不随工程提交）：

```bash
bash build.sh --clean
```

## 六、验证方法

### 1. 生成测试数据

```bash
python3 scripts/gen_data.py --out data
```

默认生成 `float16`、形状 `[8, 2048]` 的确定性测试数据（`--shape N2 N1` 和
`--seed` 可调）：

- `data/x.bin`：输入 `x`
- `data/y.bin`：输入 `y`
- `data/golden_z.bin`：以 float32 计算 `x + y` 后舍入到 float16 的期望结果

### 2. 运行算子得到实际输出

在已安装算子包并具备 NPU 的环境中，使用 CANN 的单算子运行工具（如 msOpST），
或用 `npu_op_code_gen` 自动生成的 aclnn 接口编写调用程序，以 `x.bin`、`y.bin` 为输入，
将结果按相同的小端 `float16` 裸格式写出为 `data/output_z.bin`。

### 3. 对比输出

```bash
python3 scripts/verify_result.py data/output_z.bin data/golden_z.bin --shape 8 2048
```

默认阈值：`rtol = 1e-3`、`atol = 1e-3`。脚本打印元素个数、最大绝对/相对误差和
不一致元素数量；全部通过时输出 `PASS` 且退出码为 0，否则输出 `FAIL` 并返回 1。

### 4. 检查交付结构

```bash
python3 scripts/check_delivery.py
```

该脚本检查根目录是否恰好为 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、
`CMakeLists.txt`、`README.md` 六项，并检查必需文件以及 `.git`、缓存、编译产物等禁止项。

## 七、约束说明

- 仅支持 `float16`、ND、二维输入；`x`、`y` 形状必须完全相同。
- 支持任意正整数二维尺寸；`[8, 2048]` 仅为默认测试样例，不要求单核整除或 32 字节对齐。
- 交付目录不包含 `build/`、缓存、日志、压缩包或任何 Git 元数据；请遵循题目要求，
  不要在该目录内执行 `git init`。
