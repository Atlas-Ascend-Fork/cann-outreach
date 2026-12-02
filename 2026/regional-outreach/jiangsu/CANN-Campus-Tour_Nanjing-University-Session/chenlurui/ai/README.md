# add_custom 算子工程

基于 **Ascend C** 的自定义算子 `add_custom`：对两个输入张量 `x`、`y` 执行逐元素加法，
返回结果张量 `z`，数学公式为 **z = x + y**。

---

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名 | `add_custom`（Kernel 入口函数 `AddCustom`） |
| 计算 | 逐元素加法 `z = x + y` |
| 输入 | `x`、`y`，两个 2D 张量 |
| 输出 | `z`，与 `x` 形状一致的 2D 张量 |
| Shape | 2 维，`[N2, N1]`（N2 行、N1 列） |
| 数据类型 | `float16`（half） |
| 数据格式 | `ND` |
| 并行策略 | 按固定块（16K 个 half）切分，多核按 block 轮转分配，尾块按实际元素数处理 |

## 2. 工程目录结构

```
.
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 构建配置（Tiling 生成 / host / kernel / 打包）
├── README.md                # 本说明
├── op_host/                 # Host 侧实现与 Tiling
│   ├── add_custom.tiling    # Tiling 数据结构定义（构建期生成头文件）
│   └── default/
│       └── op_proto.cpp     # Host 侧实现（InferShape / GetWorkspaceSize / Tiling）
├── op_kernel/
│   └── add_custom.cc        # Kernel 侧实现（Ascend C）
└── scripts/
    ├── verify.sh            # 一键验证（构建 + 数值验证）
    └── test_add_custom.py   # 数值验证脚本（NPU 运行并与 CPU 参考比对）
```

> 本交付目录不包含 Git 元数据、缓存、编译产物、日志或压缩包；
> 构建产物统一输出到 `build/`（构建后产生，不属于交付内容）。

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | CANN 支持的 Linux 平台（如 Ubuntu 20.04 / 22.04） |
| 硬件 | Ascend AI 处理器（默认目标 `ascend910b`，可选 `ascend310b` 等） |
| 软件 | CANN（建议 8.x，如 `8.0.RC2`），已包含 `set_env.sh` |
| 验证依赖 | Ascend 版 PyTorch（`torch` + `torch_npu`），用于数值验证 |

构建默认目标架构为 `ascend910b`，可通过 `./build.sh <arch>` 指定其它架构。
Host/Kernel 代码中个别框架 API 名称可能随 CANN 小版本微调，如编译报错请以所装
CANN 版本的头文件为准做等价替换（本工程的 Tiling 布局与计算逻辑不受影响）。

## 4. 编译命令

```bash
# 1) 加载 CANN 环境（路径按实际安装位置调整）
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# 2) 进入工程目录并构建（默认 ascend910b）
cd <工程目录>
./build.sh

# 或指定目标架构
./build.sh ascend310b
```

`build.sh` 会自动定位 CANN toolkit（优先 `TOOLKIT_HOME` / `ASCEND_HOME_PATH` /
`ASCEND_HOME` 环境变量，其次常见默认安装路径），通常无需手动指定。

构建成功后，算子产物输出到 `build/out/`：

```
build/out/
├── opproto/   # libop_proto.so（Host 侧注册 / Tiling）
├── tiling/    # add_custom_tiling.h、add_custom.tiling
└── kernel/    # add_custom.o（按架构编译的 Kernel）
```

## 5. 验证方法

### 5.1 一键验证（构建 + 数值验证）

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
./scripts/verify.sh              # 构建并运行数值验证
```

### 5.2 分步验证

```bash
# 步骤 1：构建
./build.sh

# 步骤 2：完成算子注册（按 CANN 版本二选一）
#   方式 A：将构建产物加入自定义算子搜索路径
export ASCEND_CUSTOM_OPS_PATH=$(pwd)/build/out
#   方式 B：在框架侧显式注册后，以 torch_npu.npu.add_custom 调用

# 步骤 3：运行数值验证
python3 scripts/test_add_custom.py --shape 1024,2048 --seed 42
```

### 5.3 验证说明

`scripts/test_add_custom.py` 在 NPU 上运行 `add_custom`（float16、2D `[N2, N1]`、ND），
并与 CPU 参考结果逐元素比对，打印最大绝对误差并给出通过/失败结论：

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `--arch` | 目标架构（仅用于日志） | `ascend910b` |
| `--shape` | 2D 形状 `N2,N1` | `1024,2048` |
| `--seed` | 随机种子 | `42` |

> 若当前环境未注册算子，脚本会打印注册指引并以非零码退出（构建与注册是验证的前置条件）。
